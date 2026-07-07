import json
import re
import ast
from typing import List, Dict
from openai import OpenAI
import os

DATA_PATH = "./contest_data.json"          # 或 contest_data.json
OUTPUT_MH_PATH = "submit_mh.jsonl"

# ====================== LLM 配置 ======================
api_key = os.getenv("aliyun_API_key")
client = OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=api_key,
)

def call_llm(prompt: str, model="deepseek-v4-flash") -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        extra_body={
            "do_sample": False,
            "enable_search": True
        }
    )
    return resp.choices[0].message.content.strip()


# ====================== Multi-Hop 专用 Parser ======================
class MHParser:
    def __init__(self):
        self.contexts = []  # list of dict: title, sentences, paragraph

    def parse_contexts(self, contexts: List[Dict]):
        """解析 multi_hop_qa 的 contexts 字段"""
        self.contexts = contexts

    def search_by_keywords(self, keywords: List[str], max_results: int = 8) -> List[Dict]:
        """根据关键词搜索相关 contexts（title + paragraph）"""
        results = []
        seen = set()
        
        for ctx in self.contexts:
            title = ctx.get("title", "")
            paragraph = ctx.get("paragraph", "")
            sentences = ctx.get("sentences", [])
            text = f"{title} {paragraph} {' '.join(sentences)}".lower()
            
            score = sum(1 for kw in keywords if kw.lower() in text)
            
            if score > 0 and title not in seen:
                results.append({
                    "title": title,
                    "paragraph": paragraph,
                    "sentences": sentences,
                    "score": score
                })
                seen.add(title)
        
        # 按匹配度排序
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:max_results]


# ====================== 子问题处理 ======================
def decompose_question(question: str) -> List[str]:
    """将主问题拆解为有序子问题"""
    prompt = f"""You are a multi-hop reasoning expert.
Break down the following question into 3-6 clear, sequential sub-questions.
Each sub-question should help answer the next one.

Question: {question}

Output ONLY a Python list of strings, like:
["Sub question 1?", "Sub question 2?", ...]

Sub-questions:"""

    response = call_llm(prompt)
    try:
        subqs = ast.literal_eval(response.strip())
        if isinstance(subqs, list):
            return [q.strip() for q in subqs if q.strip()]
    except:
        pass
    # 兜底
    return [question]


def extract_keywords(sub_question: str, history: List[str]) -> List[str]:
    
    prompt = f"""Extract 6-12 useful keywords/phrases for searching contexts.

Sub-question: {sub_question}

History:
{history}

Return ONLY a Python list of strings."""

    response = call_llm(prompt)
    try:
        kws = ast.literal_eval(response.strip())
        if isinstance(kws, list):
            return [k.strip() for k in kws if len(k.strip()) > 1][:12]
    except:
        pass
    return re.findall(r'\b\w[\w\s-]+\b', sub_question)[:10]


def answer_sub_question(sub_q: str, relevant_contexts: List[Dict], history: List) -> str:
    """仅使用当前相关 contexts 回答子问题"""
    context_text = "\n\n".join(
        f"【{'title: ' + c['title']}】\n{'sentences: ' + ', '.join(c['sentences'])} \n{'paragraph: '+c['paragraph']}" for c in relevant_contexts
    )
    
    prompt = f"""You are an expert at multi-hop question answering.
    Use ONLY the following contexts to answer the sub-question.
    If there are missing information in the contexts while dealing with real-world problems, it can be considered to use prior knowledge for answering.


Contexts:
{context_text}

History:
{history}

Sub-question: {sub_q}

If there is not enough information to answer, please return "Unknown" here.
Answer with ONLY the short final answer, no explanation."""

    print(f"\n[LLM Prompt for SubQ] {prompt}...")
    return call_llm(prompt)

def final_summary_when_max_steps(original_question: str, history: List, contexts: List) -> str:
        """当超过最大子问题数时，直接调用模型输出最终答案"""
        prompt = f"""You have reached the maximum number of reasoning steps.

Original Question: {original_question}

History:
{history}

All contexts:
{contexts}

Synthesize all information from the graph and previous steps.
Provide the most accurate final short answer.
If there are missing information in the contexts while dealing with real-world problems, it can be considered to use prior knowledge for answering.


Answer with ONLY the short final answer, no explanation."""

        final_answer = call_llm(prompt)
        return final_answer.strip()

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

def handle_failure_and_generate_next(sub_q: str, total_contexts: List, history: List) -> str | None:
        """失败后调用 LLM 分析关系并生成新子问题"""
        prompt = f"""Previous sub-question failed: {sub_q}
Total contexts was: {total_contexts}

History: {history}

There are no strictly correct answers to the sub-questions in the contexts.

Now you need to formulate a promising intermediate answer based on the entire text and your prior knowledge, and generate ONE new sub-question to continue the chain.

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


# ====================== 主处理流程 ======================
def process_multi_hop():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    mh_items = [item for item in data if item.get("task_type") == "multi_hop_qa"]
    print(f"找到 {len(mh_items)} 道 Multi-Hop QA 题目")
    mh_items = mh_items[:10]
    
    results = []
    
    for item in mh_items:
        qid = item["id"]
        question = item["question"]
        contexts = item.get("contexts", [])
        
        print(f"\n=== Processing ID {qid} ===")
        
        parser = MHParser()
        parser.parse_contexts(contexts)
        
        sub_questions = decompose_question(question)
        print(f"拆解为 {len(sub_questions)} 个子问题")
        
        history = []
        final_answer = ""
        
        # for i, sub_q in enumerate(sub_questions):
        i = 0
        while i < len(sub_questions):
            sub_q = sub_questions[i]
            print(f"  SubQ {i+1}: {sub_q}")
            
            # 提取关键词
            keywords = extract_keywords(sub_q, history)
            print(f"    Keywords: {keywords}")
            
            # 搜索相关上下文
            relevant = parser.search_by_keywords(keywords)
            
            # 回答子问题
            answer = answer_sub_question(sub_q, relevant, history)
            if any(word in answer.lower() for word in ["none", "unknown", "n/a", "not found", "no information", "null", "no", "not available"]):
                print("  → 回答失败，触发关系分析 + 新子问题生成")
                new_sub_q, intermediate = handle_failure_and_generate_next(sub_q, parser.contexts, history)
                
                if new_sub_q:
                    sub_questions.insert(i + 1, new_sub_q)
                if intermediate:
                    answer = intermediate

            print(f"    Answer: {answer}")
            
            history.append(f"Q: {sub_q} → A: {answer}")
            final_answer = answer
            i+=1
            if(i>13):
                print("  → 超过最大子问题数，停止处理")
                final_answer = final_summary_when_max_steps(question, history, contexts)
                break
            elif(i==len(sub_questions)):
                final_answer = final_summary(question, history)


        
        result = {"id": qid, "answer": final_answer}
        results.append(result)
        
        # 实时写入
        with open(OUTPUT_MH_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    
    print(f"\n✅ Multi-Hop QA 处理完成！结果已保存至 {OUTPUT_MH_PATH}")


if __name__ == "__main__":
    process_multi_hop()