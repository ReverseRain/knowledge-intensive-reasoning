import json
import pandas as pd
from pathlib import Path
from typing import List, Dict
from openai import OpenAI
import os
import ast

# ==================== 配置 ====================
DATA_PATH = "./test_diff3.json"
OUTPUT_PATH = "submit_table_qa.jsonl"   # 先只输出 table qa 的结果

# 可选：使用 Grok / OpenAI / 本地模型
USE_LLM = True
# 示例：用 Grok（xAI）或 OpenAI
LLM_MODEL = "grok"   # 或 "gpt-4o-mini"
api_key = os.getenv("aliyun_API_key")

client = OpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", 
        api_key=api_key,
    )
# =============================================

def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_table_qa(data):
    return [item for item in data if item.get("task_type") == "table_qa"]

def table_to_df(table: dict) -> pd.DataFrame:
    return pd.DataFrame(table["rows"], columns=table["header"])

import re
# ... 其他 imports

def filter_relevant_subtable(df: pd.DataFrame, keywords: List[str]) -> pd.DataFrame:

    df_str = df.astype(str).apply(lambda x: x.str.lower())
    
    row_mask = pd.Series(False, index=df.index)
    
    for kw in keywords:
        kw = kw.lower().strip()

        matches = df_str.apply(lambda col: col.str.contains(kw, case=False, na=False, regex=False))
        row_mask |= matches.any(axis=1)

    if not row_mask.any():
        return df
    
    filtered_df = df[row_mask].copy()
    if(len(filtered_df) < 3):
        return df
    # useful_cols = []
    # for col in df.columns:
    #     col_lower = str(col).lower()
    #     if any(kw.lower() in col_lower for kw in keywords):
    #         useful_cols.append(col)
    #         continue
        
    #     col_data = df_str[col]
    #     if col_data.str.contains('|'.join([re.escape(k) for k in keywords if len(k)>1]), 
    #                              case=False, na=False, regex=True).any():
    #         useful_cols.append(col)

    # if len(useful_cols) < 3:
    #     name_match_cols = [col for col in df.columns 
    #                       if any(k.lower() in str(col).lower() for k in keywords)]
    #     useful_cols = list(dict.fromkeys(name_match_cols + useful_cols))
    
    # filtered_df = filtered_df[useful_cols]
    
    return filtered_df

def extract_keywords(question: str) -> List[str]:
    """为子问题提取关键词"""
    
    prompt = f"""Extract 6-12 useful keyword for searching in the table.

Question: {question}


Rules:
- Return ONLY a Python list of strings.
- Prioritize exact entity IDs and important relations.
- Limit to 8-12 most relevant keywords.
- Do not add explanation.

Example output:
["1738", "glimmercup", "scored", "players"]
"""

    response = call_llm(prompt,"deepseek-v4-flash")
    try:
        kws = ast.literal_eval(response.strip())
        if isinstance(kws, list):
            return [k.strip() for k in kws if len(k.strip()) > 1][:12]
    except:
        pass
    return re.findall(r'\b\w[\w\s-]+\b', question)[:10]

def solve_table_question(q: dict) -> str:
    df = table_to_df(q["table"])
    question = q["question"].lower().strip()
    keywords = extract_keywords(question)
    df = filter_relevant_subtable(df, keywords)
    print("keywords:", keywords)
    
    # ==================== LLM 兜底（复杂推理） ====================
    if USE_LLM:
        prompt = f"""You are an expert at table QA.
Question: {q["question"]}
Table:
{df.to_csv(index=False)}

Answer with ONLY the final short answer, no explanation."""
        print("LLM Prompt", prompt)
        
        # 这里替换成你的 LLM 调用方式
        answer = call_llm(prompt,"MiniMax-M2.5")
        return answer.strip()
    
    # 规则不够就返回 "NEED_LLM"
    return "NEED_MANUAL"



def call_llm(prompt: str, model: str) -> str:
    """替换成你的 LLM 调用"""
    # 示例：Grok / xAI API
    # from xai import Grok
    # client = Grok()
    # resp = client.chat.completions.create(model="grok-beta", messages=[{"role":"user", "content":prompt}])
    # return resp.choices[0].message.content

    # 临时返回（测试用）
    print("LLM Prompt sent for:", prompt[:100] + "...")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=0,
        # extra_body={
        #     "enable_thinking": True  # 开启深度思考模式
        # }
    )
    return resp.choices[0].message.content


# ==================== 主流程 ====================
if __name__ == "__main__":
    data = load_data()
    table_questions = extract_table_qa(data)
    
    print(f"找到 {len(table_questions)} 道 Table QA")
    # table_questions = table_questions[20:30] 
    
    results = []
    for q in table_questions:
        ans = solve_table_question(q)
        results.append({"id": q["id"], "answer": ans})
        print(f"ID {q['id']}: {ans}")
    

    # 保存为 jsonl
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    print(f"\n✅ Table QA 结果已保存到 {OUTPUT_PATH}")