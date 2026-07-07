import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any
from openai import OpenAI
import os

# DATA_PATH = "./test_diff2.json"
DATA_PATH = "./contest_data.json"
OUTPUT_KG_PATH = "submit_kg.jsonl"

api_key = os.getenv("aliyun_API_key")
client = OpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", 
        api_key=api_key,
    )

def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_kg_questions(data):
    return [item for item in data if item.get("task_type") == "knowledge_graph"]

# ==================== KG 解析器 ====================
class KGParser:
    def __init__(self):
        self.triples = []           # 原始三元组列表
        self.entity_to_rel = defaultdict(list)  # 实体 -> [(relation, value), ...]
        self.rel_to_entities = defaultdict(list)
    
    def parse_input(self, input_text: str):
        """解析 KG input 字符串"""

        marker = "knowledge graph triples:"
        start_index = input_text.find(marker)

        # 截取标记之后的部分，并去除首尾空白
        after_marker = input_text[start_index + len(marker):].strip()
        # 按 | 分割三元组
        raw_triples = [t.strip() for t in after_marker.split("|") if t.strip()]
        
        for triple in raw_triples:
            # 尝试匹配 "实体 relation 值" 模式
            # match = re.match(r'(.+?)\s+(.+?)\s+(.+)', triple.strip())
            # match = re.match(r'^([^.]+)\s+([\w.]+)\s+([^.]+)$', triple.strip())
            match = re.match(r'^(.+?)\s+(\S+\.\S+)\s+(.+)$', triple.strip())
            if match:
                entity = match.group(1).strip()
                relation = match.group(2).strip()
                value = match.group(3).strip()
                self.triples.append((entity, relation, value))
                
                self.entity_to_rel[entity].append((relation, value))
                self.rel_to_entities[relation].append((entity, value))
            else:
                print(f"Warning: Could not parse triple: {triple}")
                # 兜底：直接存
                self.triples.append((triple,'',''))
    
    def search(self, keyword: str, case_sensitive=False) -> List:
        """搜索包含关键词的三元组"""
        results = []
        for e, r, v in self.triples:
            text = f"{e} {r} {v}"
            if case_sensitive:
                if keyword in text:
                    results.append((e, r, v))
            else:
                if keyword.lower() in text.lower():
                    results.append((e, r, v))
        return results

# ==================== LLM 调用示例 ====================
def call_llm_for_kg(question: str, relevant_triples: List, history: List, model="deepseek-v4-flash") -> str:
    """用 LLM 做最终推理（推荐）"""
    context = "\n".join([f"{e} | {r} | {v}" for e, r, v in relevant_triples[:30]])  # 限制长度
    
    prompt = f"""You are an expert at knowledge graph reasoning.
Use ONLY the following triples to answer the question. 
If there are missing information in the knowledge graph while dealing with real-world problems, it can be considered to use prior knowledge for answering.

History:
{history}

Triples:
{context}

Question: {question}

Answer with ONLY the short final answer, no explanation."""

    # ==================== 替换成你的 LLM 调用 ====================
    # 示例：Grok
    # from xai import Grok
    # client = Grok()
    # resp = client.chat.completions.create(model=model, messages=[{"role":"user", "content":prompt}], temperature=0)
    # return resp.choices[0].message.content.strip()

    # 临时测试用
    print(f"\n[LLM Prompt for ID] Question: {question[:80]}...")
    print("prompt is ",prompt)
    resp = call_llm(prompt)

    return resp

def call_llm(prompt: str, model="deepseek-v4-flash") -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=0,
        extra_body={
            "do_sample": False,  # 贪婪解码，不采样
            "enable_thinking": True,
            "enable_search": True,
            "search_options": {"enable_search_extension": True, "search_strategy": "max"},
        }
    )
    return resp.choices[0].message.content


def decompose_question(original_question: str) -> List[str]:
    """第一步：让模型把问题拆分成有序子问题列表"""
    prompt = f"""You are a reasoning expert. Break down the following question into a clear, ordered list of sub-questions.
Each sub-question should build on the previous one.
Output ONLY a Python list of strings.

Question: {original_question}

Example output:
["Who created Work_W1 ?", "What is the research area of that creator ?"]

Answer:"""

    response = call_llm(prompt)
    
    # 尝试解析 list
    try:
        # 简单提取 list
        import ast
        sub_questions = ast.literal_eval(response.strip())
        if isinstance(sub_questions, list):
            return [q.strip() for q in sub_questions if q.strip()]
    except:
        pass
    
    # 兜底：按行分割
    lines = [line.strip() for line in response.split('\n') if line.strip() and not line.startswith('[')]
    return lines or [original_question]

def final_summary( original_question: str, history: List) -> str:
        prompt = f"""You have already answered all the sub-questions. 
        Please answer the original question based on the question-answer chain of the sub-questions.

Original Question: {original_question}

History Chain:
{history}


Synthesize all information from the graph and previous steps.
Provide the most accurate final short answer.
If there are missing information in the contexts while dealing with real-world problems, it can be considered to use prior knowledge for answering.

Answer with ONLY the short final answer, no explanation."""

        final_answer = call_llm(prompt)
        return final_answer.strip()

def react_kg_with_subquestions(question: str, parser: KGParser) -> str:

    sub_questions = decompose_question(question)
    print(f"拆分成 {len(sub_questions)} 个子问题：")
    for i, sq in enumerate(sub_questions):
        print(f"  {i+1}. {sq}")
    
    history = []
    current_answer = None
    
    i = 0
    while i < len(sub_questions):
    # for i in range(len(sub_questions)):
        sub_q = sub_questions[i]
        print(f"\n--- Step {i+1}/{len(sub_questions)} ---")
        print(f"SubQ: {sub_q}")
        
        # keywords = re.findall(r'\b[A-Z]\S*', sub_q)
        # keywords = re.findall(r'\b[A-Z][a-zA-Z0-9_\-]*', sub_q)
        keywords = get_keywords_llm(sub_q, history)
        print("keywords ",keywords)
        if current_answer:
            
            items = current_answer.replace('，', ',').split(',')
            items = [item.strip() for item in items if item.strip()]
            
            keywords.extend(items)

        # print("keywords ",keywords)
        relevant = []
        for kw in keywords[:8]:
            relevant.extend(parser.search(kw))
        
        relevant = list(dict.fromkeys(relevant))
        # print("relevant2 ",relevant)

        answer = call_llm_for_kg(sub_q, relevant, history)

        if any(word in answer.lower() for word in ["none", "unknown", "n/a", "not found", "no information", "null"]):
            print("  → 回答失败，触发关系分析 + 新子问题生成")
            new_sub_q, intermediate = handle_failure_and_generate_next(sub_q, relevant, history)
            
            if new_sub_q:
                sub_questions.insert(i + 1, new_sub_q)
            if intermediate:
                answer = intermediate

        history.append(f"{{sub-question: {sub_q}, answer: {answer}}}")

        current_answer = answer
        print(f"Current Answer: {current_answer}")
        i+= 1
        if(i==len(sub_questions)):
            current_answer = final_summary(question, history)
    return current_answer

def handle_failure_and_generate_next(sub_q: str, relevant_triples: List, history: List) -> str | None:
        """失败后调用 LLM 分析关系并生成新子问题"""
        prompt = f"""Previous sub-question failed: {sub_q}
Relevant triples was: {relevant_triples}

History: {history}

Task:
1. Identify what is missing.
2. Suggest the most reasonable prior knowledge to fill the gap (if any).
3. Generate next sub-question or final inference.

There are no strictly correct answers to the sub-questions in the graph. Look at the knowledge graph for indirect paths.

Find the most promising intermediate entity and generate ONE new sub-question to continue the chain.

Output in this format:
Intermediate: [entity name]
New sub-question: [new question]"""

        response = call_llm(prompt)
        
        new_sub, intermediate = None, None 
        # 尝试提取新子问题
        if "New sub-question:" in response:
            new_sub = response.split("New sub-question:")[-1].strip()
            print(f"  → Generated new sub-question: {new_sub}")
        
        if "Intermediate:" in response:
            intermediate = response.split("Intermediate:")[-1].strip()
            print(f"  → Suggested intermediate entity: {intermediate}")
        
        
        return new_sub, intermediate

def get_keywords_llm(sub_question: str, history: List[str]) -> List[str]:
    """
    使用 LLM 从当前子问题 + 历史中提取高质量关键词
    优先提取：实体名称（如 Product_P1, Movement_M1, Organization_O1）和关系谓词（如 influenced, launched_in_campaign）
    """
    history_str = "\n".join(history[-3:]) if history else ""  # 只取最近几次，避免过长
    
    prompt = f"""You are an expert at extracting search keywords for a knowledge graph.

Task: Extract the most useful keywords from the current sub-question.
Focus on:
- Entity names (e.g. Product_P1, Movement_M1, Organization_O1, Person_A, Event_E2)
- Important relationship predicates (e.g. influenced, launched_in_campaign, part_of, endorsed_by, promoted_in_market)
- Key attributes or types
- Useful history for answering the current sub-question

Current sub-question: {sub_question}

Recent history:
{history_str}

Rules:
- Return ONLY a Python list of strings.
- Prioritize exact entity IDs and important relations.
- Limit to 8-12 most relevant keywords.
- Do not add explanation.

Example output:
["Movement_M1", "influenced", "Organization_O1", "artworks", "part_of"]

Keywords:"""

    response = call_llm(prompt)
    

    import ast
    keywords = ast.literal_eval(response.strip())
    if isinstance(keywords, list):
        # 清理
        keywords = [k.strip() for k in keywords if k.strip() and len(k.strip()) > 1]
        return keywords[:12]

# ==================== 主处理流程 ====================
def process_kg():
    data = load_data()
    kg_questions = extract_kg_questions(data)
    
    print(f"找到 {len(kg_questions)} 道 Knowledge Graph 题目")
    kg_questions = kg_questions[10:11]
    
    results = []
    parser = KGParser()
    
    for q in kg_questions:
        qid = q["id"]
        question = q["question"]
        input_text = q.get("input", "")
        
        # 1. 解析当前题的 KG
        parser = KGParser()   # 每题重新解析，避免污染
        parser.parse_input(input_text)
        
        # 2. 提取关键词（简单规则）
        # keywords = re.findall(r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b', question)
        # keywords = re.findall(r'\b[A-Z]\S*', question)
        # print("keywords:", keywords)
        
        # relevant = []
        # for kw in keywords[:5]:   # 取前几个关键词
        #     relevant.extend(parser.search(kw))
        # print("relevant:", relevant)
        # # 去重
        # relevant = list(dict.fromkeys(relevant))
        # print("relevant 2:", relevant)
        
        # # 3. 调用 LLM 推理
        # answer = call_llm_for_kg(question, relevant)

        answer = react_kg_with_subquestions(question, parser)
        
        result = {"id": qid, "answer": answer}
        results.append(result)
        print(f"ID {qid} → {answer}")

        with open(OUTPUT_KG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
    
    # 保存结果
    # with open(OUTPUT_KG_PATH, "w", encoding="utf-8") as f:
    #     for r in results:
    #         f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    print(f"\n✅ KG 结果保存至 {OUTPUT_KG_PATH}")

if __name__ == "__main__":
    process_kg()