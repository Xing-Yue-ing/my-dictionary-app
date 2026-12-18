import os
import re
import json
import time
import math
import html
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="词典信息智能标注系统", page_icon="📖", layout="wide")

# ============================================================
# 1. API Key
# ============================================================
DEEPSEEK_API_KEY = DEEPSEEK_API_KEY = st.secrets["DEEPSEEK_API_KEY"]
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

# ============================================================
# 2. 通用工具 + 恢复最初的配图检索（无过滤限制）
# ============================================================
LEXICON_DB = "lexicon_db"
TERM_DB = "term_db"
os.makedirs(LEXICON_DB, exist_ok=True)
os.makedirs(TERM_DB, exist_ok=True)


def search_wikimedia_images(query, limit=4):
    """
    恢复最开始的 Wikimedia Commons 检索逻辑：
    - 不做任何黑名单过滤、不删结果
    - 先用原始 query 搜；如果多词短语因 AND 搜索返回空，自动拆成核心短词重试
    """
    if not query or not str(query).strip():
        return []
    q = str(query).strip()

    candidates = [q]
    parts = [p for p in re.split(r"[\s,，、/]+", q) if p.strip()]
    if len(parts) > 1:
        # 长词/核心词优先，例如 "woman in qipao" -> "qipao" 优先
        parts_sorted = sorted(parts, key=len, reverse=True)
        candidates.extend(parts_sorted[:4])
    candidates = list(dict.fromkeys([c for c in candidates if c]))

    url = "https://commons.wikimedia.org/w/api.php"
    headers = {"User-Agent": "PragmaticAnnotatorDemo/1.0 (academic use)"}

    for cand in candidates:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {cand}",
            "gsrnamespace": 6,
            "gsrlimit": max(limit, 4),
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": 400,
        }
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=12)
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            urls = []
            for page in pages.values():
                info = page.get("imageinfo", [])
                if info:
                    img_url = info[0].get("thumburl") or info[0].get("url")
                    if img_url:
                        urls.append(img_url)
            if urls:
                return urls[:limit]
        except Exception:
            continue
    return []


def _to_list(v):
    if not v:
        return []
    if isinstance(v, str):
        return [v.strip()] if v.strip() else []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return []


def fetch_entry_images(entry, word, limit=4):
    """按 配图搜索词 -> 备选词 -> 词目 依次检索，返回图片URL列表和使用的检索词"""
    terms = []
    terms.extend(_to_list(entry.get("配图搜索词")))
    terms.extend(_to_list(entry.get("备选图片搜索词")))
    if word:
        terms.append(str(word).strip())

    terms = list(dict.fromkeys([t for t in terms if t]))
    images = []
    seen = set()

    for t in terms[:8]:
        urls = search_wikimedia_images(t, limit=limit)
        for u in urls:
            if u not in seen:
                seen.add(u)
                images.append(u)
            if len(images) >= limit:
                break
        if len(images) >= limit:
            break

    return images[:limit], terms[:6]


def clean_json_text(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw, flags=re.I).strip()
        raw = re.sub(r"```$", "", raw).strip()
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    return raw


def _repair_json_text(raw):
    """从可能被截断/带噪的模型输出中尽量恢复出一个 dict。"""
    if not raw or not str(raw).strip():
        return None
    s = clean_json_text(str(raw))

    # 1) 直接解析
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2) 提取首尾大括号之间
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # 3) json_repair 兜底（若已安装）
    try:
        from json_repair import repair_json
        obj = json.loads(repair_json(s))
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 4) 截断修复：从尾部逐步回退，补全未闭合括号
    try:
        tries = 0
        for cut in range(len(s), 0, -1):
            cand = s[:cut].rstrip()
            if not cand:
                continue
            if cand[-1] not in ',}"]':
                continue
            tries += 1
            if tries > 800:
                break
            cand = re.sub(r",\s*$", "", cand)
            stack, in_str, esc = [], False, False
            for ch in cand:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack.append(ch)
                elif ch in "}]":
                    if stack:
                        stack.pop()
            if in_str:
                cand += '"'
            closing = "".join("}" if c == "{" else "]" for c in reversed(stack))
            try:
                obj = json.loads(cand + closing)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    except Exception:
        pass

    return None


def call_llm_json(system_prompt, user_prompt, temperature=0.1, max_tokens=1800, retries=2):
    last_err = None
    last_raw = ""
    for _ in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = response.choices[0]
            content = (choice.message.content if choice.message else "") or ""
            last_raw = content.strip()
            if not last_raw:
                last_err = "模型返回空内容"
                time.sleep(1)
                continue
            parsed = _repair_json_text(last_raw)
            if parsed is not None:
                return parsed, None
            last_err = "模型返回的 JSON 无法解析（可能被截断）"
            time.sleep(1)
        except Exception as e:
            last_err = str(e)
            time.sleep(1)

    parsed = _repair_json_text(last_raw)
    if parsed is not None:
        return parsed, None
    return None, last_err


def render_card(title, content, color="#f0f2f6"):
    st.markdown(
        f"""
        <div style="padding:14px;border-radius:10px;background-color:{color};margin-bottom:10px;">
            <div style="font-weight:700;margin-bottom:6px;">{title}</div>
            <div style="white-space:pre-wrap;">{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_state(key, default=""):
    if key not in st.session_state:
        st.session_state[key] = default


def safe_join(v, sep="、"):
    if not v:
        return ""
    if isinstance(v, (list, tuple)):
        return sep.join(map(str, v))
    return str(v)


def safe_filename(word):
    s = re.sub(r"[^\w\u4e00-\u9fff-]", "_", str(word).strip())
    return (s[:80] or "unnamed")


def save_json(db_dir, entry, word):
    path = os.path.join(db_dir, f"{safe_filename(word)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False, indent=2)
    return path


def load_json(db_dir, word):
    path = os.path.join(db_dir, f"{safe_filename(word)}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# ============================================================
# 3. 语义网络
# ============================================================
def _safe_float(v, default=0.5):
    try:
        if v is None:
            return default
        if isinstance(v, str):
            m = re.search(r"-?\d+(\.\d+)?", v)
            return float(m.group(0)) if m else default
        return float(v)
    except Exception:
        return default


def _infer_level_by_rank(idx, total):
    if total <= 3:
        return "核心" if idx == 0 else "中间"
    if idx < max(1, round(total * 0.15)):
        return "核心"
    if idx < max(2, round(total * 0.5)):
        return "中间"
    return "边缘"


def normalize_semantic_network(entry, core_word, is_term=False):
    raw_net = None
    if isinstance(entry, dict):
        raw_net = entry.get("语义网络") or entry.get("术语语义网络")
        if raw_net is None and is_term:
            raw_net = entry.get("术语网络")

    if isinstance(raw_net, dict):
        raw_nodes = raw_net.get("节点") or raw_net.get("nodes") or raw_net.get("词节点") or []
        raw_edges = raw_net.get("边") or raw_net.get("edges") or raw_net.get("关系边") or []
    elif isinstance(raw_net, list):
        raw_nodes, raw_edges = [], raw_net
    else:
        raw_nodes, raw_edges = [], []

    legacy_rels = []
    if isinstance(entry, dict):
        legacy_rels = entry.get("语义关系网络") or entry.get("相关术语") or []

    if not raw_nodes and not raw_edges and legacy_rels:
        nodes_tmp = [{
            "词": str(core_word), "词频": 100, "中心性": 1.0, "层级": "核心",
            "类别": "核心词", "说明": str(core_word)
        }]
        edges_tmp = []
        rel_groups = {}
        seen_targets = {str(core_word)}
        for r in legacy_rels:
            if not isinstance(r, dict):
                continue
            rel = str(r.get("关系", "相关词")).strip() or "相关词"
            w = str(r.get("词") or r.get("术语") or r.get("词目") or r.get("目标") or "").strip()
            desc = str(r.get("说明", "")).strip()
            if not w or w in seen_targets:
                continue
            seen_targets.add(w)
            rel_groups.setdefault(rel, []).append(w)
            nodes_tmp.append({
                "词": w,
                "词频": max(20, 95 - len(nodes_tmp) * 4),
                "中心性": max(0.15, 0.92 - len(nodes_tmp) * 0.04),
                "层级": "中间" if len(nodes_tmp) <= 8 else "边缘",
                "类别": rel,
                "说明": desc,
            })
            edges_tmp.append({
                "源": str(core_word), "目标": w, "关系": rel,
                "共现强度": max(0.35, 0.82 - len(nodes_tmp) * 0.025),
                "说明": desc,
            })
        for rel, words in rel_groups.items():
            for i in range(len(words) - 1):
                edges_tmp.append({
                    "源": words[i], "目标": words[i + 1],
                    "关系": f"{rel}簇内共现",
                    "共现强度": max(0.3, 0.68 - i * 0.05),
                    "说明": f"同一语义簇内共现：{rel}",
                })
        raw_nodes, raw_edges = nodes_tmp, edges_tmp

    nodes = {}
    for n in raw_nodes or []:
        if isinstance(n, str):
            n = {"词": n}
        if not isinstance(n, dict):
            continue
        wid = str(n.get("词") or n.get("术语") or n.get("name") or n.get("id") or n.get("词目") or "").strip()
        if not wid:
            continue
        nodes[wid] = {
            "id": wid,
            "词": wid,
            "词频": _safe_float(n.get("词频") or n.get("词频估分") or n.get("freq"), 50.0),
            "中心性": _safe_float(n.get("中心性") or n.get("centrality"), 0.5),
            "层级": str(n.get("层级") or n.get("level") or "").strip(),
            "类别": str(n.get("类别") or n.get("簇") or n.get("cluster") or n.get("类别/簇") or "相关").strip() or "相关",
            "说明": str(n.get("说明") or n.get("desc") or n.get("description") or "").strip(),
        }

    edges = []
    for e in raw_edges or []:
        if not isinstance(e, dict):
            continue
        src = str(e.get("源") or e.get("source") or e.get("from") or e.get("起点") or "").strip()
        tgt = str(e.get("目标") or e.get("target") or e.get("to") or e.get("终点") or "").strip()
        if not src or not tgt or src == tgt:
            continue
        rel = str(e.get("关系") or e.get("type") or e.get("relation") or "相关词").strip() or "相关词"
        raw_w = _safe_float(e.get("共现强度") or e.get("权重") or e.get("weight") or e.get("强度"), 0.5)
        if raw_w > 10:
            w = min(1.0, raw_w / 100.0)
        elif raw_w > 1.5:
            w = min(1.0, raw_w / 10.0)
        else:
            w = max(0.05, min(1.0, raw_w))
        desc = str(e.get("说明") or e.get("desc") or "").strip()
        edges.append({"源": src, "目标": tgt, "关系": rel, "共现强度": w, "说明": desc})
        if src not in nodes:
            nodes[src] = {"id": src, "词": src, "词频": 50.0, "中心性": 0.5, "层级": "", "类别": rel, "说明": ""}
        if tgt not in nodes:
            nodes[tgt] = {"id": tgt, "词": tgt, "词频": 50.0, "中心性": 0.5, "层级": "", "类别": rel, "说明": ""}

    if core_word and str(core_word).strip() not in nodes:
        nodes[str(core_word).strip()] = {
            "id": str(core_word).strip(), "词": str(core_word).strip(),
            "词频": 100.0, "中心性": 1.0, "层级": "核心", "类别": "核心词", "说明": str(core_word),
        }
    if not nodes:
        return {"nodes": [], "edges": []}

    wdeg = {nid: 0.0 for nid in nodes}
    for e in edges:
        if e["源"] in wdeg:
            wdeg[e["源"]] += e["共现强度"]
        if e["目标"] in wdeg:
            wdeg[e["目标"]] += e["共现强度"]

    max_wdeg = max(wdeg.values()) if wdeg else 1.0
    sorted_by_imp = sorted(nodes.values(), key=lambda x: (x["中心性"], x["词频"], wdeg.get(x["id"], 0)), reverse=True)

    for rank, n in enumerate(sorted_by_imp):
        nid = n["id"]
        c = n["中心性"]
        if c <= 0 or c > 1.5:
            c = max(0.1, min(1.0, wdeg.get(nid, 0) / (max_wdeg + 1e-6)))
        n["中心性"] = max(0.05, min(1.0, c))
        freq = n["词频"]
        if freq <= 0 or freq > 200:
            freq = max(10.0, min(100.0, 100.0 * (n["中心性"] * 0.6 + (wdeg.get(nid, 0) / (max_wdeg + 1e-6)) * 0.4)))
        n["词频"] = max(5.0, min(100.0, freq))
        lv = n["层级"]
        if lv not in ("核心", "中间", "边缘"):
            lv = "核心" if (core_word and nid == str(core_word).strip()) else _infer_level_by_rank(rank, len(nodes))
        if core_word and nid == str(core_word).strip():
            lv = "核心"
        n["层级"] = lv
        if not n["类别"] or n["类别"] == "相关":
            rels = []
            for e in edges:
                if e["源"] == nid:
                    rels.append((e["共现强度"], e["关系"]))
                elif e["目标"] == nid:
                    rels.append((e["共现强度"], e["关系"]))
            n["类别"] = sorted(rels, reverse=True)[0][1] if rels else "相关"

    if len(edges) < max(8, len(nodes)):
        cluster_groups = {}
        for n in nodes.values():
            if n["id"] != str(core_word).strip():
                cluster_groups.setdefault(n["类别"], []).append(n["id"])
        existing_pairs = {tuple(sorted((e["源"], e["目标"]))) for e in edges}
        for cat, members in cluster_groups.items():
            for i in range(len(members) - 1):
                a, b = members[i], members[i + 1]
                pair = tuple(sorted((a, b)))
                if pair not in existing_pairs:
                    existing_pairs.add(pair)
                    edges.append({
                        "源": a, "目标": b,
                        "关系": f"{cat}簇内共现",
                        "共现强度": 0.38,
                        "说明": f"同类/同簇关联：{cat}",
                    })

    if len(nodes) > 45:
        keep_ids = {x["id"] for x in sorted_by_imp[:45]}
        nodes = {k: v for k, v in nodes.items() if k in keep_ids}
        edges = [e for e in edges if e["源"] in keep_ids and e["目标"] in keep_ids]

    return {"nodes": list(nodes.values()), "edges": edges}


def _compute_center_periphery_layout(nodes, edges):
    ids = [n["id"] for n in nodes]
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: (0.0, 0.0)}

    pos = {}
    level_map = {x["id"]: x["层级"] for x in nodes}
    cluster_map = {x["id"]: x["类别"] for x in nodes}
    centrality_map = {x["id"]: x["中心性"] for x in nodes}

    cores = [x["id"] for x in nodes if x["层级"] == "核心"]
    if not cores:
        cores = sorted(ids, key=lambda i: centrality_map.get(i, 0), reverse=True)[:max(1, min(3, n // 8))]
        for c in cores:
            level_map[c] = "核心"
    noncores = [i for i in ids if level_map[i] != "核心"]

    clusters = {}
    for i in noncores:
        clusters.setdefault(cluster_map[i], []).append(i)
    cluster_names = sorted(clusters.keys(), key=lambda c: (-len(clusters[c]), str(c))) or ["相关"]
    if not clusters:
        clusters["相关"] = []

    m = len(cluster_names)
    for ci, cname in enumerate(cluster_names):
        angle_center = 2 * math.pi * ci / m
        members = clusters[cname]
        members.sort(key=lambda i: (level_map[i] != "中间", -centrality_map.get(i, 0)))
        k = len(members)
        spread = min(0.9, 0.28 * max(k - 1, 1))
        for j, nid in enumerate(members):
            lv = level_map[nid]
            base_r = 0.72 if lv == "中间" else 1.28
            base_r += ((j % 3) - 1) * 0.05
            angle = angle_center + ((j - (k - 1) / 2.0) * (spread / max(k - 1, 1)) if k > 1 else 0)
            pos[nid] = [base_r * math.cos(angle), base_r * math.sin(angle)]

    for j, nid in enumerate(cores):
        angle = 2 * math.pi * j / max(len(cores), 1) + 0.4
        r = 0.10 if len(cores) <= 2 else 0.20
        pos[nid] = [r * math.cos(angle), r * math.sin(angle)]

    adj = {i: [] for i in ids}
    for e in edges:
        s, t, w = e["源"], e["目标"], e["共现强度"]
        if s in adj and t in adj:
            adj[s].append((t, w))
            adj[t].append((s, w))

    target_r = {"核心": 0.0, "中间": 0.78, "边缘": 1.30}
    for it in range(45):
        disp = {i: [0.0, 0.0] for i in ids}
        for a_i in range(n):
            for b_i in range(a_i + 1, n):
                a, b = ids[a_i], ids[b_i]
                dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                dist2 = dx * dx + dy * dy + 0.008
                dist = math.sqrt(dist2)
                force = min(0.55, 0.022 / dist2)
                ux, uy = dx / dist, dy / dist
                disp[a][0] += ux * force
                disp[a][1] += uy * force
                disp[b][0] -= ux * force
                disp[b][1] -= uy * force
        for a in ids:
            for b, w in adj[a]:
                dx, dy = pos[b][0] - pos[a][0], pos[b][1] - pos[a][1]
                dist = math.sqrt(dx * dx + dy * dy) + 1e-6
                force = 0.012 * (0.35 + w) * (dist - 0.30)
                ux, uy = dx / dist, dy / dist
                disp[a][0] += ux * force
                disp[a][1] += uy * force
                disp[b][0] -= ux * force
                disp[b][1] -= uy * force
        for a in ids:
            tr = target_r.get(level_map[a], 1.0)
            cr = math.sqrt(pos[a][0] ** 2 + pos[a][1] ** 2) + 1e-6
            ux, uy = pos[a][0] / cr, pos[a][1] / cr
            drift = (tr - cr) * (0.20 if level_map[a] == "核心" else 0.075)
            disp[a][0] += ux * drift
            disp[a][1] += uy * drift
        step = 0.32 * (1.0 - it / 70.0)
        for a in ids:
            pos[a][0] += disp[a][0] * step
            pos[a][1] += disp[a][1] * step
            r = math.sqrt(pos[a][0] ** 2 + pos[a][1] ** 2) + 1e-6
            if r > 1.65:
                pos[a][0] *= 1.65 / r
                pos[a][1] *= 1.65 / r
    return {k: (v[0], v[1]) for k, v in pos.items()}


def plot_semantic_network(core_word, entry_or_relations, title=None, is_term=False):
    if isinstance(entry_or_relations, dict):
        net = normalize_semantic_network(entry_or_relations, core_word, is_term=is_term)
    else:
        net = normalize_semantic_network({"语义关系网络": entry_or_relations}, core_word, is_term=is_term)

    nodes, edges = net["nodes"], net["edges"]
    if not nodes:
        st.info("暂无可绘制的语义网络节点。")
        return
    if len(nodes) == 1 and not edges:
        st.info("仅识别到中心节点，暂未生成足够的关系网络。")
        return

    pos = _compute_center_periphery_layout(nodes, edges)
    n_nodes, n_edges = len(nodes), len(edges)
    density = n_edges / (n_nodes * (n_nodes - 1) / 2) if n_nodes > 1 else 0.0
    avg_w = sum(e["共现强度"] for e in edges) / n_edges if n_edges else 0.0

    fig = go.Figure()
    bands = [
        ("强共现边 (≥0.70)", 0.70, 1.01, "rgba(31,78,140,0.88)", 3.2),
        ("中共现边 (0.40–0.70)", 0.40, 0.70, "rgba(52,152,219,0.55)", 1.8),
        ("弱共现边 (<0.40)", 0.0, 0.40, "rgba(149,165,166,0.32)", 0.85),
    ]
    for band_name, lo, hi, color, base_width in bands:
        edge_x, edge_y = [], []
        for e in edges:
            if lo <= e["共现强度"] < hi:
                s, t = e["源"], e["目标"]
                if s in pos and t in pos:
                    x0, y0 = pos[s]
                    x1, y1 = pos[t]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
        if edge_x:
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y, mode="lines",
                line=dict(width=base_width, color=color),
                name=band_name, hoverinfo="skip", legendgroup="edges",
            ))

    level_styles = {
        "核心": {"color": "#1f4e8c", "border": "white", "min_size": 34, "max_size": 58},
        "中间": {"color": "#2e86de", "border": "white", "min_size": 20, "max_size": 36},
        "边缘": {"color": "#f39c12", "border": "white", "min_size": 12, "max_size": 24},
    }
    for lv in ("核心", "中间", "边缘"):
        xs, ys, texts, sizes, hovers = [], [], [], [], []
        stl = level_styles[lv]
        for n in nodes:
            if n["层级"] != lv or n["id"] not in pos:
                continue
            x, y = pos[n["id"]]
            norm_freq = max(0.0, min(1.0, n["词频"] / 100.0))
            norm_cent = max(0.0, min(1.0, n["中心性"]))
            size = stl["min_size"] + (stl["max_size"] - stl["min_size"]) * (0.55 * norm_cent + 0.45 * norm_freq)
            xs.append(x); ys.append(y); texts.append(n["词"]); sizes.append(size)
            hovers.append(
                f"<b>{n['词']}</b><br>层级：{n['层级']}<br>类别/簇：{n['类别']}<br>"
                f"词频：{n['词频']:.0f}<br>中心性：{n['中心性']:.2f}<br>{n['说明']}"
            )
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers+text", text=texts,
                textposition="top center" if lv == "核心" else "bottom center",
                textfont=dict(size=13 if lv == "核心" else (11 if lv == "中间" else 9.5), color="#111"),
                hovertext=hovers, hoverinfo="text",
                marker=dict(size=sizes, color=stl["color"], line=dict(width=2 if lv == "核心" else 1.2, color=stl["border"])),
                name=f"{lv}节点（大小=词频/中心性）", legendgroup="nodes",
            ))

    fig.update_layout(
        title=title or f"“{core_word}”语义网络图（节点大小=词频/中心性，连线粗细=共现强度）",
        showlegend=True, height=640, margin=dict(l=20, r=20, t=56, b=20),
        xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white",
        legend=dict(orientation="v", yanchor="top", y=0.98, xanchor="left", x=1.01,
                    bgcolor="rgba(255,255,255,0.85)", bordercolor="#ddd", borderwidth=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    core_nodes = [n["词"] for n in nodes if n["层级"] == "核心"]
    mid_nodes = [n["词"] for n in nodes if n["层级"] == "中间"]
    edge_nodes = [n["词"] for n in nodes if n["层级"] == "边缘"]
    st.markdown("**网络统计**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("节点数", f"{n_nodes}")
    c2.metric("边数", f"{n_edges}")
    c3.metric("网络密度", f"{density:.2f}")
    c4.metric("平均共现强度", f"{avg_w:.2f}")
    st.caption(
        f"核心节点（{len(core_nodes)}）：{safe_join(core_nodes) or '无'}  ｜  "
        f"中间层（{len(mid_nodes)}）：{safe_join(mid_nodes[:12])}{'…' if len(mid_nodes) > 12 else ''}  ｜  "
        f"边缘层（{len(edge_nodes)}）：{safe_join(edge_nodes[:12])}{'…' if len(edge_nodes) > 12 else ''}"
    )

    st.markdown("**词典式语义关系列表（含共现强度）**")
    for e in sorted(edges, key=lambda x: x["共现强度"], reverse=True)[:24]:
        st.markdown(
            f"- **{e['关系']}**：{e['源']} —— {e['目标']}（共现强度 {e['共现强度']:.2f}）"
            + (f"；{e['说明']}" if e["说明"] else "")
        )

    with st.expander("📋 查看节点表（词频 / 中心性 / 中心—边缘层级 / 类别簇）"):
        df_nodes = pd.DataFrame([
            {"词": n["词"], "词频": round(n["词频"], 1), "中心性": round(n["中心性"], 2),
             "层级": n["层级"], "类别/簇": n["类别"], "说明": n["说明"]}
            for n in sorted(nodes, key=lambda x: (-x["中心性"], -x["词频"]))
        ])
        st.dataframe(df_nodes, use_container_width=True, hide_index=True)

    with st.expander("🔗 查看边表（源 / 目标 / 关系 / 共现强度）"):
        df_edges = pd.DataFrame([
            {"源": e["源"], "目标": e["目标"], "关系": e["关系"],
             "共现强度": round(e["共现强度"], 2), "说明": e["说明"]}
            for e in sorted(edges, key=lambda x: -x["共现强度"])
        ])
        st.dataframe(df_edges, use_container_width=True, hide_index=True)


# ============================================================
# 4. 门户
# ============================================================
init_state("user_mode", None)

MODES = [
    ("🔎 普通用户查词", "general"),
    ("🎓 二语学习词典", "learner"),
    ("🌐 翻译词典", "translator"),
    ("🤝 跨文化词典", "intercultural"),
    ("📱 网络新词词典", "cyber"),
    ("🗺️ 方言词典", "dialect"),
    ("🏛️ 学科术语查询", "terminology"),
]
MODE_LABEL = {key: label for label, key in MODES}


def render_portal():
    st.title("📖 词典信息智能标注系统")
    st.markdown("请选择您的使用场景：")
    st.divider()
    cols = st.columns(3)
    for idx, (label, key) in enumerate(MODES):
        with cols[idx % 3]:
            if st.button(label, key=f"portal_btn_{key}", use_container_width=True):
                st.session_state["user_mode"] = key
                st.rerun()


# ============================================================
# 5. 普通用户查词
# ============================================================
DICT_ENTRY_SYSTEM = """你是一名词典编纂、语法学、语用学、历史语言学、计算语言学与文化语言学专家。
请严格按照词典微观结构生成词条。
要求：
1. 只输出合法 JSON，不要 markdown，不要解释。
2. 必须有“核心释义”：一句真正的词典释义，绝不能写成“一张展示……的图片”。
3. 义项按词性分组，每个义项必须标“使用频率”（高频/中频/低频/罕见）。
4. 词性与形态必须按词性填写专属信息：
   - 动词：及物性、不及物子类（非宾格/非作格）、子类判定依据、论元结构、时态/体/态屈折变化、派生形式、词根词缀分析、句法限制。
   - 名词：可数性（可数名词/不可数名词/单复数同形）、复数或屈折形式、量词与搭配、派生形式、词根词缀分析、句法限制。
   - 形容词/副词：级与重叠/构成方式、形态变化、派生形式、词根词缀分析、句法限制。
   - 不适用字段直接省略或留空，绝对不要写“不适用”“N/A”“无”。
5. 必须包含“历时演变”模块。
6. 必须包含“语义网络”模块：18-30 个节点，35-70 条边，禁止纯星形。
7. 语用与文化信息必须完整丰富。
8. “图片描述”仅用于配图说明，不要当成释义；配图搜索词必须是 2-3 个具体英文或中文短词（如 qipao, cheongsam, crying woman）。
9. 不要输出音频链接、元数据、UGC、动画建议、颜色编码、意象图式、认知框架。"""

DICT_ENTRY_PROMPT = """请为词目【{word}】生成完整词典词条。语言提示：{language}
严格按以下 JSON 结构输出：
{{
  "_schema_version": 10,
  "词目": "{word}",
  "核心释义": "一句词典式简明释义。",
  "是否为文化词": true,
  "发音与语音": {{
    "音标": "...",
    "英式音标": "...",
    "美式音标": "...",
    "重音": "...",
    "音节划分": "...",
    "注音或拼音": "...",
    "发音提示": "..."
  }},
  "词性与形态": [
    {{
      "词性": "名词 n.",
      "可数性": "可数名词/不可数名词/单复数同形",
      "复数形式": "如：qipao / qipaos",
      "量词与搭配": "如：一件旗袍",
      "形态变化": "名词屈折或构形变化说明",
      "派生形式": ["..."],
      "词根词缀分析": "...",
      "句法限制": "..."
    }}
  ],
  "释义与义项": [
    {{
      "词性": "名词 n.",
      "义项": [
        {{
          "编号": 1,
          "释义": "...",
          "使用频率": "高频/中频/低频/罕见",
          "语体色彩": "中性/口语/书面/贬义/褒义",
          "例句": ["..."],
          "常见搭配": ["..."]
        }}
      ]
    }}
  ],
  "历时演变": {{
    "是否有明显历时变化": true,
    "总体轨迹": "...",
    "演变阶段": [
      {{
        "时期": "古代 / 近代 / 现代 / 当代",
        "词类与主要义项": "...",
        "新增或消亡义项": "...",
        "色彩倾向": "...",
        "褒贬倾向分数": 5,
        "典型例句": "...",
        "出处或文献依据": "...",
        "说明": "..."
      }}
    ]
  }},
  "语义网络": {{
    "节点": [{{"词": "...", "词频": 98, "中心性": 1.0, "层级": "核心", "类别": "核心词", "说明": "..."}}],
    "边": [{{"源": "...", "目标": "...", "关系": "同义词", "共现强度": 0.93, "说明": "..."}}]
  }},
  "语用与语境": {{
    "语域": "...",
    "褒贬色彩": "...",
    "礼貌层级": "...",
    "面子威胁程度": 5,
    "冒犯强度": 5,
    "权势与亲疏适配": "...",
    "语境依赖程度": "...",
    "语用标签": ["..."],
    "语用条件": "...",
    "受限语境": ["..."],
    "语用限制说明": "...",
    "典型例句": [{{"原文": "...", "翻译": "...", "语境": "...", "语用功能": "..."}}]
  }},
  "文化信息": {{
    "文化背景与图式": "...",
    "文化基元与联想": ["..."],
    "跨文化对比与缺省": "...",
    "文化禁忌与敏感性": "...",
    "跨文化误读风险": "...",
    "文化注释": "..."
  }},
  "参见": [{{"词": "...", "说明": "..."}}],
  "二语易错点": ["..."],
  "近义辨析": [{{"表达A": "...", "表达B": "...", "区别": "..."}}],
  "配图搜索词": ["qipao", "cheongsam"],
  "备选图片搜索词": ["chinese dress"],
  "图片描述": "仅用于配图说明"
}}"""


def _is_verb_pos(pos_text):
    s = str(pos_text or "")
    return ("动" in s) or bool(re.search(r"\bv\.", s, re.I))


def _is_noun_pos(pos_text):
    s = str(pos_text or "")
    return ("名" in s) or bool(re.search(r"\bn\.", s, re.I))


def _valid_field(v):
    if v is None:
        return False
    s = str(v).strip()
    return s not in ("", "不适用", "无", "N/A", "n/a", "-", "—", "无及物性")


def _get_core_definition(entry):
    core = str(entry.get("核心释义") or "").strip()
    if core and "图片" not in core and "一张" not in core:
        return core
    groups = entry.get("释义与义项", []) or []
    for g in groups:
        if not isinstance(g, dict):
            continue
        for s in g.get("义项", []) or []:
            if isinstance(s, dict):
                text = str(s.get("释义") or "").strip()
                if text and "图片" not in text and "一张" not in text:
                    return text
    return ""


def _render_dict_entry(entry, word):
    form = entry.get("发音与语音", {}) or {}
    forms = entry.get("词性与形态", []) or []
    pos_summary = safe_join([x.get("词性", "") for x in forms if isinstance(x, dict)])
    core_def = _get_core_definition(entry)

    st.markdown(
        f"""
    <div style="padding:24px;border-radius:16px;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:white;margin-bottom:16px;">
        <div style="font-size:12px;opacity:0.8;letter-spacing:1px;">DICTIONARY ENTRY</div>
        <div style="font-size:34px;font-weight:700;margin:4px 0;">{entry.get('词目', word)}</div>
        <div style="font-size:15px;margin:6px 0;">
            {' ｜ '.join(filter(None, [form.get('音标', '') or form.get('英式音标', ''), pos_summary]))}
        </div>
        <div style="font-size:16px;opacity:0.96;margin-top:10px;">{core_def if core_def else ''}</div>
    </div>""",
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("💾 保存到本地词条库", key=f"dict_save_{safe_filename(word)}", use_container_width=True):
            path = save_json(LEXICON_DB, entry, word)
            st.success(f"已保存 → {path}")
    with b2:
        st.download_button(
            "⬇️ 下载词条 JSON",
            data=json.dumps(entry, ensure_ascii=False, indent=2),
            file_name=f"{safe_filename(word)}_entry.json",
            mime="application/json",
            key=f"dict_dl_{safe_filename(word)}",
            use_container_width=True,
        )
    with b3:
        if st.button("🔄 重新生成并覆盖", key=f"dict_regen_{safe_filename(word)}", use_container_width=True):
            st.session_state["general_force_regen"] = word
            st.rerun()

    st.markdown("### 🖼️ 词条配图")
    img_urls, used_terms = fetch_entry_images(entry, word, limit=4)
    if img_urls:
        cols = st.columns(min(len(img_urls), 4))
        for i, u in enumerate(img_urls[:4]):
            with cols[i]:
                st.image(u, caption=f"候选图 {i+1}", use_container_width=True)
        if entry.get("图片描述"):
            st.caption(f"配图说明：{entry.get('图片描述', '')}")
        st.caption(f"检索词：{safe_join(used_terms)} ｜ 来源：Wikimedia Commons")
    else:
        st.info(
            f"未检索到在线图片。\n\n**图片描述**：{entry.get('图片描述', '暂无')}\n\n"
            f"**建议搜索词**：{safe_join(used_terms)}"
        )

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🔊 发音与词性形态", "📚 义项与历时演变", "🔗 语义网络与参见", "💬 语用与文化", "🎓 二语易错点"]
    )

    with tab1:
        st.markdown("#### 🔊 发音与语音")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**音标**：{form.get('音标', '')}")
            st.markdown(f"**英式**：{form.get('英式音标', '')}")
            st.markdown(f"**美式**：{form.get('美式音标', '')}")
        with c2:
            st.markdown(f"**重音**：{form.get('重音', '')}")
            st.markdown(f"**音节划分**：{form.get('音节划分', '')}")
            st.markdown(f"**注音/拼音**：{form.get('注音或拼音', '')}")
        with c3:
            st.markdown(f"**发音提示**：{form.get('发音提示', '')}")

        st.divider()
        st.markdown("#### ⚙️ 词性与形态")
        if not forms:
            st.info("暂无")
        for f in forms:
            if not isinstance(f, dict):
                continue
            pos = f.get("词性", "")
            st.markdown(f"##### {pos}")
            is_verb = _is_verb_pos(pos)
            is_noun = _is_noun_pos(pos)

            if is_verb:
                c1, c2 = st.columns(2)
                with c1:
                    if _valid_field(f.get("及物性")):
                        st.markdown(f"**及物性**：{f.get('及物性')}")
                    if _valid_field(f.get("不及物子类")):
                        st.markdown(f"**不及物子类**：{f.get('不及物子类')}")
                    if _valid_field(f.get("论元结构")):
                        st.markdown(f"**论元结构**：{f.get('论元结构')}")
                with c2:
                    if _valid_field(f.get("子类判定依据")):
                        st.markdown(f"**子类判定依据**：{f.get('子类判定依据')}")
                    if _valid_field(f.get("句法限制")):
                        st.markdown(f"**句法限制**：{f.get('句法限制')}")
            elif is_noun:
                c1, c2 = st.columns(2)
                with c1:
                    if _valid_field(f.get("可数性")):
                        st.markdown(f"**可数性**：{f.get('可数性')}")
                    if _valid_field(f.get("复数形式")):
                        st.markdown(f"**复数/屈折形式**：{f.get('复数形式')}")
                    if _valid_field(f.get("量词与搭配")):
                        st.markdown(f"**量词与搭配**：{f.get('量词与搭配')}")
                with c2:
                    if _valid_field(f.get("句法限制")):
                        st.markdown(f"**句法限制**：{f.get('句法限制')}")
            else:
                for key in ("级与重叠", "构成方式与句法位置", "句法限制"):
                    if _valid_field(f.get(key)):
                        st.markdown(f"**{key}**：{f.get(key)}")

            if _valid_field(f.get("形态变化")):
                if not (is_noun and _valid_field(f.get("复数形式")) and f.get("形态变化") == f.get("复数形式")):
                    st.markdown(f"**形态/屈折变化**：{f.get('形态变化')}")
            if f.get("派生形式"):
                st.markdown(f"**派生形式**：{safe_join(f['派生形式'])}")
            if _valid_field(f.get("词根词缀分析")):
                st.markdown(f"**词根词缀分析**：{f.get('词根词缀分析')}")

    with tab2:
        view = st.radio(
            "查看方式：",
            ["📚 共时义项", "📈 历时演变"],
            horizontal=True,
            key=f"dict_sem_view_{safe_filename(word)}",
        )
        if view.startswith("📚"):
            groups = entry.get("释义与义项", []) or []
            if not groups:
                st.info("暂无")
            for g in groups:
                if not isinstance(g, dict):
                    continue
                st.markdown(f"##### {g.get('词性', '')}")
                for item in g.get("义项", []) or []:
                    if not isinstance(item, dict):
                        continue
                    st.markdown(
                        f"**{item.get('编号', '')}. {item.get('释义', '')}** "
                        f"`{item.get('使用频率', '')}` `{item.get('语体色彩', '')}`"
                    )
                    if item.get("例句"):
                        st.markdown("例句：" + "；".join(map(str, item["例句"])))
                    if item.get("常见搭配"):
                        st.markdown("搭配：" + "、".join(map(str, item["常见搭配"])))
        else:
            evo = entry.get("历时演变", {}) or {}
            if not isinstance(evo, dict) or not evo:
                st.info("暂无历时演变信息")
            else:
                st.markdown(f"**总体轨迹**：{evo.get('总体轨迹', '')}")
                stages = evo.get("演变阶段", []) or []
                rows = []
                for s in stages:
                    if not isinstance(s, dict):
                        continue
                    rows.append({
                        "时期": s.get("时期", ""),
                        "词类与主要义项": s.get("词类与主要义项", ""),
                        "新增/消亡": s.get("新增或消亡义项", ""),
                        "色彩倾向": s.get("色彩倾向", ""),
                        "褒贬倾向分数": s.get("褒贬倾向分数", s.get("贬义倾向分数", 5)),
                        "典型例句": s.get("典型例句", ""),
                        "出处/依据": s.get("出处或文献依据", ""),
                        "说明": s.get("说明", ""),
                    })
                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True)
                    try:
                        df_plot = df.copy()
                        df_plot["褒贬倾向分数"] = pd.to_numeric(df_plot["褒贬倾向分数"], errors="coerce").fillna(5)
                        fig = px.line(
                            df_plot, x="时期", y="褒贬倾向分数", markers=True,
                            title="历时褒贬倾向变化（0=强贬义，5=中性，10=强褒义）",
                        )
                        fig.update_yaxes(range=[0, 10], title="褒贬倾向分数")
                        fig.update_xaxes(title="时期")
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        pass

    with tab3:
        st.markdown("#### 🔗 语义关系网络")
        plot_semantic_network(word, entry, is_term=False)

        st.divider()
        st.markdown("#### 🔎 参见与互参跳转")
        refs = entry.get("参见", []) or []
        if not refs:
            st.info("暂无参见词条")
        for i, r in enumerate(refs):
            if not isinstance(r, dict):
                continue
            ref_word = r.get("词") or r.get("词目") or r.get("目标") or ""
            desc = r.get("说明", "")
            cols = st.columns([4, 1])
            cols[0].markdown(f"- **{ref_word}**：{desc}")
            if ref_word:
                if cols[1].button("参见跳转", key=f"dict_ref_{safe_filename(word)}_{i}_{safe_filename(ref_word)}"):
                    st.session_state["general_word_input"] = ref_word
                    st.session_state["general_pending_word"] = ref_word
                    st.rerun()

    with tab4:
        st.markdown("#### 💬 语用与语境")
        prag = entry.get("语用与语境", {}) or {}
        if isinstance(prag, dict):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**语域**：{prag.get('语域', '')}")
                st.markdown(f"**褒贬色彩**：{prag.get('褒贬色彩', '')}")
                st.markdown(f"**礼貌层级**：{prag.get('礼貌层级', '')}")
                st.markdown(f"**语境依赖程度**：{prag.get('语境依赖程度', '')}")
            with c2:
                st.markdown(f"**面子威胁程度**：{prag.get('面子威胁程度', '')} / 10")
                st.markdown(f"**冒犯强度**：{prag.get('冒犯强度', '')} / 10")
                st.markdown(f"**语用标签**：{safe_join(prag.get('语用标签', []))}")
            if prag.get("权势与亲疏适配"):
                st.info("**权势与亲疏适配**：" + str(prag["权势与亲疏适配"]))
            if prag.get("语用条件"):
                st.markdown("**语用条件**：" + str(prag["语用条件"]))
            if prag.get("语用限制说明"):
                st.markdown("**语用限制说明**：" + str(prag["语用限制说明"]))
            if prag.get("受限语境"):
                st.warning("**受限语境**：" + safe_join(prag["受限语境"], "；"))
            for ex in prag.get("典型例句", []) or []:
                if isinstance(ex, dict):
                    st.markdown(
                        f"> **{ex.get('原文', '')}**  \n> {ex.get('翻译', '')}  \n> 语境：{ex.get('语境', '')} ｜ 功能：{ex.get('语用功能', '')}"
                    )

        st.divider()
        st.markdown("#### 🌍 文化信息")
        cul = entry.get("文化信息", {}) or {}
        if isinstance(cul, dict) and cul:
            if cul.get("文化背景与图式"):
                st.markdown("**文化背景与图式**：" + str(cul["文化背景与图式"]))
            if cul.get("文化基元与联想"):
                st.markdown("**文化基元与联想**：" + safe_join(cul["文化基元与联想"]))
            if cul.get("跨文化对比与缺省"):
                st.info("**跨文化对比与缺省**：" + str(cul["跨文化对比与缺省"]))
            if cul.get("文化禁忌与敏感性"):
                st.warning("**文化禁忌与敏感性**：" + str(cul["文化禁忌与敏感性"]))
            if cul.get("跨文化误读风险"):
                st.error("**跨文化误读风险**：" + str(cul["跨文化误读风险"]))
            if cul.get("文化注释"):
                st.markdown("**文化注释**：" + str(cul["文化注释"]))
        else:
            st.info("暂无文化信息")

    with tab5:
        errs = entry.get("二语易错点", []) or []
        if errs:
            st.warning("二语学习易错点：\n- " + "\n- ".join(map(str, errs)))
        else:
            st.info("暂无")
        diff = entry.get("近义辨析", []) or []
        if diff:
            st.markdown("#### 近义辨析")
            for x in diff:
                if isinstance(x, dict):
                    st.markdown(f"- **{x.get('表达A', '')}** vs **{x.get('表达B', '')}**：{x.get('区别', '')}")


def _render_scene_assistant_result(res):
    st.success("已生成得体表达建议")
    st.markdown(f"### 💡 一句话推荐：{res.get('一句话推荐', '')}")
    render_card("推荐说法", res.get("推荐说法", ""), color="#e8f5e9")
    render_card("为什么这样说合适", res.get("为什么这样说合适", ""))
    st.markdown("#### ✅ 备选说法")
    for item in res.get("备选说法", []) or []:
        if isinstance(item, dict):
            st.markdown(
                f"- **{item.get('说法', '')}** ｜ 得体度：{item.get('得体度', '')} ｜ "
                f"适用：{item.get('适用关系', '')}  \n  {item.get('说明', '')}"
            )
    st.markdown("#### ❌ 不建议说法")
    for item in res.get("不建议说法", []) or []:
        if isinstance(item, dict):
            st.markdown(
                f"- **{item.get('说法', '')}** ｜ 风险：{item.get('风险', '')}  \n  "
                f"{item.get('为什么不合适', '')}"
            )
    st.markdown("#### 🎯 不同关系下怎么说")
    rel_map = res.get("不同关系下怎么说", {}) or {}
    if isinstance(rel_map, dict):
        c1, c2 = st.columns(2)
        for i, (k, v) in enumerate(rel_map.items()):
            with (c1 if i % 2 == 0 else c2):
                render_card(k, v)
    if res.get("礼貌与得体要点"):
        st.info("**礼貌与得体要点**：" + safe_join(res.get("礼貌与得体要点", []), "；"))
    if res.get("缓和语或礼貌标记"):
        st.markdown("**可用缓和语/礼貌标记**：" + safe_join(res.get("缓和语或礼貌标记", [])))
    if res.get("禁忌与避雷"):
        st.error("**禁忌与避雷**：" + str(res.get("禁忌与避雷", "")))
    if res.get("简短示例对话"):
        st.markdown("**示例对话**")
        for line in res.get("简短示例对话", []) or []:
            st.markdown(f"- {line}")


def render_general():
    st.title("🔎 普通用户查词")
    st.caption("词典查词 + 场景表达助手。")

    mode = st.radio(
        "请选择功能：",
        ["📖 词典查词", "💬 场景表达助手"],
        horizontal=True,
        key="general_top_mode",
    )

    if mode == "📖 词典查词":
        init_state("general_word_input", "")
        init_state("general_result", None)
        init_state("general_last_word", "")

        st.write("💡 **快速示例：**")
        ex_cols = st.columns(6)
        examples = ["旗袍", "哭", "开心", "死", "run", "工作"]
        for i, w in enumerate(examples):
            if ex_cols[i].button(w, key=f"general_ex_{i}"):
                st.session_state["general_word_input"] = w
                st.session_state["general_pending_word"] = w
                st.rerun()

        user_word = st.text_input("请输入要查询的词目：", key="general_word_input")
        lang = st.selectbox("语言提示：", ["自动判断", "英语", "汉语", "方言/网络词", "多语"], key="general_lang")

        query_clicked = st.button("🔍 查词", key="general_search_btn", type="primary")
        pending = st.session_state.pop("general_pending_word", None)
        force_regen = st.session_state.pop("general_force_regen", None)

        target_word = None
        if force_regen:
            target_word = force_regen
        elif pending:
            target_word = pending
        elif query_clicked and user_word.strip():
            target_word = user_word.strip()

        if target_word:
            target_word = str(target_word).strip()
            cached = load_json(LEXICON_DB, target_word)
            need_generate = True
            if cached and cached.get("_schema_version") == 10 and not force_regen:
                st.session_state["general_result"] = cached
                st.session_state["general_last_word"] = target_word
                need_generate = False

            if need_generate:
                with st.spinner(f"正在查询【{target_word}】并生成词典词条..."):
                    prompt = (
                        DICT_ENTRY_PROMPT.replace("{word}", target_word)
                        .replace("{language}", lang if lang != "自动判断" else "自动判断")
                    )
                    res, err = call_llm_json(DICT_ENTRY_SYSTEM, prompt, temperature=0.2, max_tokens=8000)
                    if err or not isinstance(res, dict):
                        st.error(f"查询失败：{err or '模型未返回有效词条'}")
                    else:
                        res["_schema_version"] = 10
                        st.session_state["general_result"] = res
                        st.session_state["general_last_word"] = target_word
                        save_json(LEXICON_DB, res, target_word)

        res = st.session_state.get("general_result")
        if res:
            st.success(f"查询完成：{st.session_state.get('general_last_word', '')}")
            _render_dict_entry(res, st.session_state.get("general_last_word", ""))

    else:
        st.subheader("💬 场景表达助手")
        st.caption("选择情境/对象，输入你想表达的大白话，告诉你怎么说更合适。")
        scene_options = [
            "对上级/长辈", "平级同事/同学", "正式写作/公文", "亲密朋友/家人",
            "客服/服务场景", "面试/求职", "学术会议/导师", "网络社交/群聊", "其他（自定义）",
        ]
        c1, c2 = st.columns(2)
        with c1:
            scene = st.selectbox("使用情境/对象：", scene_options, key="scene_assist_scene")
        with c2:
            custom_scene = st.text_input("自定义情境（可选）：", key="scene_assist_custom")
        relation = st.selectbox(
            "与对方的关系/权势：",
            ["不限定", "对方明显高于我/需尊敬", "大致平级/平等", "对方低于我/我需照顾对方感受", "非常亲近"],
            key="scene_assist_rel",
        )
        intent = st.text_area(
            "你想表达什么（用大白话写就行）：",
            height=100,
            placeholder="例如：我想请老师把材料寄给我；或者：我想拒绝同事的请求但不想太尴尬",
            key="scene_assist_intent",
        )
        if st.button("💬 告诉我说什么合适", key="scene_assist_btn", type="primary") and intent.strip():
            with st.spinner("正在生成得体说法..."):
                prompt = f"""
你是一名词典式表达顾问。根据情境、对象关系与用户意图给出得体表达建议，用普通用户能懂的话，只输出 JSON：
{{
  "用户想表达": "{intent}",
  "情境与对象判断": "...",
  "一句话推荐": "...",
  "推荐说法": "...",
  "备选说法": [{{"说法": "...", "得体度": "高/中/低", "适用关系": "...", "说明": "..."}}],
  "不建议说法": [{{"说法": "...", "风险": "高/中/低", "为什么不合适": "..."}}],
  "为什么这样说合适": "...",
  "礼貌与得体要点": ["..."],
  "缓和语或礼貌标记": ["..."],
  "不同关系下怎么说": {{"对上级/长辈": "...", "对平级/同事": "...", "对亲密朋友/家人": "...", "正式书面": "..."}},
  "禁忌与避雷": "...",
  "简短示例对话": ["A: ...", "B: ..."]
}}
情境：{scene} {custom_scene}
关系/权势：{relation}
用户意图：{intent}
"""
                res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=2000)
                if err:
                    st.error(f"生成失败：{err}")
                else:
                    st.session_state["scene_assist_result"] = res
        res = st.session_state.get("scene_assist_result")
        if res:
            _render_scene_assistant_result(res)


# ============================================================
# 6. 二语学习词典
# ============================================================
def render_learner():
    st.title("🎓 二语学习词典")
    tab_lex, tab_gram = st.tabs(["📘 词汇/表达学习卡", "📐 语法查询"])

    with tab_lex:
        init_state("learn_input", "")
        c1, c2, c3 = st.columns(3)
        if c1.button("示例：request", key="learn_ex1"):
            st.session_state["learn_input"] = "Could you possibly send me the file before Friday?"
            st.rerun()
        if c2.button("示例：kick the bucket", key="learn_ex2"):
            st.session_state["learn_input"] = "He kicked the bucket."
            st.rerun()
        if c3.button("示例：run", key="learn_ex3"):
            st.session_state["learn_input"] = "run"
            st.rerun()

        user_input = st.text_area("输入要学习的词或句子：", height=90, key="learn_input")
        if st.button("📘 生成学习卡", key="learn_btn", type="primary") and user_input.strip():
            prompt = f"""
你是一名二语词典教学专家。请生成学习卡，只输出 JSON：
{{
  "词目或表达": "...",
  "音标": "...",
  "词性": "...",
  "核心释义": "...",
  "形态与句法": "...",
  "常见义项": [{{"编号": 1, "释义": "...", "使用频率": "高频/中频/低频", "例句": "..."}}],
  "二语学习易错点": ["..."],
  "近义辨析": [{{"表达A": "...", "表达B": "...", "区别": "..."}}],
  "典型例句": [{{"原文": "...", "中文": "...", "说明": "..."}}],
  "小练习": {{"题目": "...", "参考答案": "...", "解析": "..."}}
}}
输入：{user_input}
"""
            res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=1800)
            if err:
                st.error(err)
            else:
                st.session_state["learn_result"] = res
        res = st.session_state.get("learn_result")
        if res:
            st.success("学习卡生成完成")
            render_card("词目", f"{res.get('词目或表达', '')}\n音标：{res.get('音标', '')}\n词性：{res.get('词性', '')}")
            st.info("核心释义：" + res.get("核心释义", ""))
            if res.get("形态与句法"):
                st.markdown("**形态与句法**：" + str(res["形态与句法"]))
            st.markdown("**常见义项**")
            for item in res.get("常见义项", []):
                st.markdown(f"- **{item.get('编号', '')}**：{item.get('释义', '')} `{item.get('使用频率', '')}`  \n  例句：{item.get('例句', '')}")
            st.warning("二语学习易错点：\n- " + "\n- ".join(res.get("二语学习易错点", [])))
            st.markdown("**近义辨析**")
            for item in res.get("近义辨析", []):
                st.markdown(f"- **{item.get('表达A', '')}** vs **{item.get('表达B', '')}**：{item.get('区别', '')}")
            st.markdown("**典型例句**")
            for item in res.get("典型例句", []):
                st.markdown(f"> **{item.get('原文', '')}**  \n> {item.get('中文', '')}  \n> {item.get('说明', '')}")
            ex = res.get("小练习") or {}
            with st.expander("✏️ 小练习"):
                st.write(ex.get("题目", ""))
                if st.button("查看答案", key="learn_ans"):
                    st.write("参考答案：" + ex.get("参考答案", ""))
                    st.write("解析：" + ex.get("解析", ""))

    with tab_gram:
        st.subheader("📐 语法查询")
        init_state("grammar_query_input", "")
        g1, g2, g3, g4 = st.columns(4)
        examples = [("非宾格动词", "非宾格动词"), ("used to", "used to"), ("虚拟语气", "虚拟语气"), ("把字句", "把字句")]
        for i, (label, q) in enumerate(examples):
            if [g1, g2, g3, g4][i].button(label, key=f"gram_ex_{i}"):
                st.session_state["grammar_query_input"] = q
                st.rerun()
        grammar_query = st.text_input("语法点 / 结构 / 句型：", placeholder="例如：used to、非宾格动词、虚拟语气、把字句", key="grammar_query_input")
        grammar_lang = st.selectbox("语言：", ["英语", "汉语", "日语", "法语", "德语", "多语对比"], key="grammar_lang")
        if st.button("📐 查询语法", key="grammar_btn", type="primary") and grammar_query.strip():
            with st.spinner("正在生成二语语法学习卡..."):
                prompt = f"""
你是二语语法教学与词典学专家。请针对语法点【{grammar_query.strip()}】（语言：{grammar_lang}）生成学习卡，只输出 JSON：
{{
  "语法点": "...",
  "结构公式": "...",
  "核心功能": "...",
  "句法位置与成分": "...",
  "使用条件与限制": ["..."],
  "二语易错点": ["..."],
  "母语对比": "...",
  "易混语法对比": [{{"语法A": "...", "语法B": "...", "区别": "..."}}],
  "典型例句": [{{"原文": "...", "中文": "...", "语法分析": "..."}}],
  "常见错误示例": [{{"错误": "...", "正确": "...", "解释": "..."}}],
  "小练习": {{"题目": "...", "参考答案": "...", "解析": "..."}}
}}
"""
                res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=2400)
                if err:
                    st.error(f"语法查询失败：{err}")
                else:
                    st.session_state["grammar_result"] = res
        gres = st.session_state.get("grammar_result")
        if gres:
            st.success("语法学习卡生成完成")
            st.markdown(f"### {gres.get('语法点', '')}")
            render_card("结构公式", gres.get("结构公式", ""), color="#e8eaf6")
            st.info("**核心功能**：" + str(gres.get("核心功能", "")))
            if gres.get("句法位置与成分"):
                st.markdown("**句法位置与成分**：" + str(gres["句法位置与成分"]))
            if gres.get("使用条件与限制"):
                st.markdown("**使用条件与限制**")
                for x in gres["使用条件与限制"]:
                    st.markdown(f"- {x}")
            if gres.get("二语易错点"):
                st.warning("**二语易错点**：\n- " + "\n- ".join(map(str, gres["二语易错点"])))
            if gres.get("母语对比"):
                render_card("母语对比", gres.get("母语对比", ""), color="#f3e5f5")
            if gres.get("易混语法对比"):
                st.markdown("**易混语法对比**")
                for item in gres["易混语法对比"]:
                    if isinstance(item, dict):
                        st.markdown(f"- **{item.get('语法A', '')}** vs **{item.get('语法B', '')}**：{item.get('区别', '')}")
            if gres.get("典型例句"):
                st.markdown("**典型例句**")
                for item in gres["典型例句"]:
                    if isinstance(item, dict):
                        st.markdown(f"> **{item.get('原文', '')}**  \n> {item.get('中文', '')}  \n> 语法分析：{item.get('语法分析', '')}")
            if gres.get("常见错误示例"):
                st.markdown("**常见错误示例**")
                for item in gres["常见错误示例"]:
                    if isinstance(item, dict):
                        st.error(f"❌ {item.get('错误', '')}  \n✅ {item.get('正确', '')}  \n解释：{item.get('解释', '')}")
            ex = gres.get("小练习") or {}
            if ex:
                with st.expander("✏️ 小练习"):
                    st.write(ex.get("题目", ""))
                    if st.button("查看语法练习答案", key="grammar_ans"):
                        st.write("参考答案：" + ex.get("参考答案", ""))
                        st.write("解析：" + ex.get("解析", ""))


# ============================================================
# 7. 翻译词典
# ============================================================
def render_translator():
    st.title("🌐 翻译词典")
    init_state("trans_input", "")
    c1, c2 = st.columns(2)
    if c1.button("示例：kick the bucket", key="trans_ex1"):
        st.session_state["trans_input"] = "He kicked the bucket."
        st.rerun()
    if c2.button("示例：let someone go", key="trans_ex2"):
        st.session_state["trans_input"] = "The company decided to let some of its employees go."
        st.rerun()
    user_input = st.text_area("输入源文本：", height=90, key="trans_input")
    if st.button("🌐 生成翻译词典条目", key="trans_btn", type="primary") and user_input.strip():
        prompt = f"""
你是一名翻译词典专家。请生成翻译词典条目，只输出 JSON：
{{
  "源文本": "...",
  "词典释义": "...",
  "直译风险": "...",
  "文化空缺": "...",
  "语域对应": "...",
  "可替换译法": [{{"译法": "...", "适用场景": "...", "说明": "..."}}],
  "禁忌与敏感提示": "...",
  "译注建议": "..."
}}
文本：{user_input}
"""
        res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=1800)
        if err:
            st.error(err)
        else:
            st.session_state["trans_result"] = res
    res = st.session_state.get("trans_result")
    if res:
        st.success("生成完成")
        render_card("词典释义", res.get("词典释义", ""))
        render_card("直译风险", res.get("直译风险", ""))
        render_card("文化空缺", res.get("文化空缺", ""))
        render_card("语域对应", res.get("语域对应", ""))
        st.markdown("**可替换译法**")
        for item in res.get("可替换译法", []):
            st.markdown(f"- **{item.get('译法', '')}**（{item.get('适用场景', '')}）：{item.get('说明', '')}")
        st.warning("禁忌与敏感提示：" + res.get("禁忌与敏感提示", ""))
        st.info("译注建议：" + res.get("译注建议", ""))


# ============================================================
# 8. 跨文化词典
# ============================================================
def render_intercultural():
    st.title("🤝 跨文化词典")
    langs = ["英语 English", "日语 日本語", "法语 Français", "德语 Deutsch", "西班牙语 Español", "韩语 한국어"]
    selected = st.selectbox("目标语言：", langs, key="inter_lang")
    lang_name = selected.split(" ", 1)[1] if " " in selected else selected
    init_state("inter_input", "")
    c1, c2, c3 = st.columns(3)
    if c1.button("示例：Could you possibly...", key="inter_ex1"):
        st.session_state["inter_input"] = "Could you possibly send it today?"
        st.rerun()
    if c2.button("示例：ちょっと難しい", key="inter_ex2"):
        st.session_state["inter_input"] = "ちょっと難しいですね。"
        st.rerun()
    if c3.button("示例：Tu es nul", key="inter_ex3"):
        st.session_state["inter_input"] = "Tu es vraiment nul."
        st.rerun()
    user_input = st.text_area("输入目标语言表达：", height=90, key="inter_input")
    if st.button("🤝 生成跨文化词典条目", key="inter_btn", type="primary") and user_input.strip():
        prompt = f"""
你是一名跨文化词典专家。目标语言是【{lang_name}】。请生成跨文化词典条目，先外语再中文，只输出 JSON：
{{
  "目标语言": "{lang_name}",
  "原句": "...",
  "字面义_外语": "...",
  "字面义_中文": "...",
  "实际含义_外语": "...",
  "实际含义_中文": "...",
  "礼貌等级_外语": "...",
  "礼貌等级_中文": "...",
  "禁忌场合_外语": ["..."],
  "禁忌场合_中文": ["..."],
  "文化背景_外语": "...",
  "文化背景_中文": "...",
  "安全替代表达_外语": ["..."],
  "安全替代表达_中文": ["..."],
  "回应建议_外语": "...",
  "回应建议_中文": "..."
}}
表达：{user_input}
"""
        res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=2000)
        if err:
            st.error(err)
        else:
            st.session_state["inter_result"] = res
    res = st.session_state.get("inter_result")
    if res:
        st.success("生成完成")
        st.markdown(f"### {res.get('原句', '')}")
        st.info(f"**字面义（外语）**：{res.get('字面义_外语', '')}\n\n**字面义（中文）**：{res.get('字面义_中文', '')}")
        st.warning(f"**实际含义（外语）**：{res.get('实际含义_外语', '')}\n\n**实际含义（中文）**：{res.get('实际含义_中文', '')}")
        st.write("**礼貌等级（外语）**：" + res.get("礼貌等级_外语", ""))
        st.write("**礼貌等级（中文）**：" + res.get("礼貌等级_中文", ""))
        st.error("**禁忌场合（外语）**：" + safe_join(res.get("禁忌场合_外语", []), "；"))
        st.error("**禁忌场合（中文）**：" + safe_join(res.get("禁忌场合_中文", []), "；"))
        st.markdown("**文化背景（外语）**：" + res.get("文化背景_外语", ""))
        st.markdown("**文化背景（中文）**：" + res.get("文化背景_中文", ""))
        st.markdown("**安全替代表达（外语）**")
        for x in res.get("安全替代表达_外语", []):
            st.markdown(f"- {x}")
        st.markdown("**安全替代表达（中文）**")
        for x in res.get("安全替代表达_中文", []):
            st.markdown(f"- {x}")
        st.success("回应建议（外语）：" + res.get("回应建议_外语", ""))
        st.success("回应建议（中文）：" + res.get("回应建议_中文", ""))


# ============================================================
# 9. 网络新词词典
# ============================================================
def render_cyber():
    st.title("📱 网络新词词典")
    init_state("cyber_input", "")
    c1, c2, c3 = st.columns(3)
    if c1.button("示例：老登", key="cy_ex1"):
        st.session_state["cyber_input"] = "老登"
        st.rerun()
    if c2.button("示例：city不city", key="cy_ex2"):
        st.session_state["cyber_input"] = "city不city"
        st.rerun()
    if c3.button("示例：句子", key="cy_ex3"):
        st.session_state["cyber_input"] = "这部电影登味太重了，全是老登说教。"
        st.rerun()
    user_input = st.text_area("输入网络词或句子：", height=90, key="cyber_input")
    if st.button("📱 生成新词条目", key="cyber_btn", type="primary") and user_input.strip():
        prompt = f"""
你是一名网络新词词典专家。请生成新词条目，只输出 JSON：
{{
  "词目": "...",
  "字面义": "...",
  "网络义": "...",
  "中老年直白解释": "...",
  "使用阶段": "...",
  "多立场": {{"批判": "...", "戏谑": "...", "亲昵": "..."}},
  "代际误读风险": "...",
  "使用禁区": "...",
  "安全替代": ["..."],
  "例句": ["..."]
}}
输入：{user_input}
"""
        res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=1800)
        if err:
            st.error(err)
        else:
            st.session_state["cyber_result"] = res
    res = st.session_state.get("cyber_result")
    if res:
        st.success("生成完成")
        st.markdown(f"### {res.get('词目', '')}")
        st.write("**字面义**：" + res.get("字面义", ""))
        st.write("**网络义**：" + res.get("网络义", ""))
        st.info("中老年直白解释：" + res.get("中老年直白解释", ""))
        st.warning("使用阶段：" + res.get("使用阶段", ""))
        mp = res.get("多立场") or {}
        c1, c2, c3 = st.columns(3)
        c1.info("批判：" + mp.get("批判", ""))
        c2.info("戏谑：" + mp.get("戏谑", ""))
        c3.info("亲昵：" + mp.get("亲昵", ""))
        st.error("代际误读风险：" + res.get("代际误读风险", ""))
        st.error("使用禁区：" + res.get("使用禁区", ""))
        st.markdown("**安全替代**")
        for x in res.get("安全替代", []):
            st.markdown(f"- {x}")
        st.markdown("**例句**")
        for x in res.get("例句", []):
            st.markdown(f"> {x}")


# ============================================================
# 10. 方言词典
# ============================================================
def render_dialect():
    st.title("🗺️ 方言词典")
    dialect_options = ["自动识别", "粤语（广府片）", "四川话（西南官话）", "东北话", "上海话/吴语", "闽南语/台语", "其他"]
    region = st.selectbox("方言区域：", dialect_options, key="dialect_region")
    init_state("dialect_text", "")
    c1, c2, c3 = st.columns(3)
    if c1.button("示例：唔该", key="dialect_ex1"):
        st.session_state["dialect_text"] = "唔该，帮我睇下呢个点读？"
        st.rerun()
    if c2.button("示例：巴适", key="dialect_ex2"):
        st.session_state["dialect_text"] = "这个火锅吃起巴适得板！"
        st.rerun()
    if c3.button("示例：你瞅啥", key="dialect_ex3"):
        st.session_state["dialect_text"] = "你瞅啥？"
        st.rerun()
    text = st.text_area("输入方言词或句子：", height=90, key="dialect_text")
    if st.button("🗣️ 查询", key="dialect_btn", type="primary") and text.strip():
        prompt = f"""
你是一名方言词典专家。请生成方言词典条目，只输出 JSON：
{{
  "方言归属": "...",
  "原表达": "...",
  "普通话对应": "...",
  "义项": [{{"释义": "...", "例句": "..."}}],
  "使用场景": ["..."],
  "冒犯风险": "...",
  "跨方言误读风险": "...",
  "标准语替代": ["..."],
  "语义关系网络": [{{"关系": "近义词", "词": "...", "说明": "..."}}],
  "量化指标": {{"地域性": 9, "口语化": 8, "亲密度": 6, "冒犯风险": 2, "正式度": 2, "跨方言可懂度": 5}},
  "图片搜索词": "..."
}}
区域提示：{region}
输入：{text}
"""
        res, err = call_llm_json("你只输出 JSON。", prompt, temperature=0.2, max_tokens=2000)
        if err:
            st.error(err)
        else:
            st.session_state["dialect_result"] = res
    res = st.session_state.get("dialect_result")
    if res:
        st.success("查询完成")
        st.markdown(f"### {res.get('原表达', '')}")
        st.write("**方言归属**：" + res.get("方言归属", ""))
        st.write("**普通话对应**：" + res.get("普通话对应", ""))
        for item in res.get("义项", []):
            st.markdown(f"- {item.get('释义', '')}  \n  例句：{item.get('例句', '')}")
        st.info("使用场景：" + safe_join(res.get("使用场景", [])))
        st.error("冒犯风险：" + res.get("冒犯风险", ""))
        st.warning("跨方言误读风险：" + res.get("跨方言误读风险", ""))
        st.markdown("**标准语替代**")
        for x in res.get("标准语替代", []):
            st.markdown(f"- {x}")
        if res.get("语义关系网络"):
            plot_semantic_network(res.get("原表达", text), res.get("语义关系网络", []))
        metrics = res.get("量化指标")
        if isinstance(metrics, dict) and metrics:
            cats = list(metrics.keys())
            vals = [float(v) for v in metrics.values()]
            fig = go.Figure(data=go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself"))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 10])), height=360)
            st.plotly_chart(fig, use_container_width=True)
        q = res.get("图片搜索词", "")
        urls = search_wikimedia_images(q, limit=3)
        if urls:
            cols = st.columns(len(urls))
            for i, u in enumerate(urls):
                with cols[i]:
                    st.image(u, caption=f"候选图 {i+1}", use_container_width=True)


# ============================================================
# 11. 学科术语查询
# ============================================================
TERM_SYSTEM = """你是一名学科术语学、百科全书编纂、科学知识图谱与学术知识组织专家。
请根据不同学科类别，动态组织词条结构，不要机械套用同一个模板。
要求：
1. 只输出合法 JSON，不要 markdown，不要解释。
2. 基本信息字段要随学科调整。
3. 分类专属章节要按学科自动选择 4-6 个板块，每个板块含章节名、概述、要点（3-5条）、代表实例。
4. 必须包含“术语语义网络”模块：18-28 节点，35-70 边，含学科子域内部边与跨簇共现边，不能星形。
5. 配图搜索词必须是具体英文/中文实物或场景短词。"""

TERM_PROMPT = """请为学科术语【{term}】（学科提示：{discipline}，语言：{language}）生成百科全书/学科词典式条目。
严格按以下 JSON 输出：
{{
  "_schema_version": 5,
  "术语": "{term}",
  "学科": "...",
  "外文名": "...",
  "一句话定义": "...",
  "基本信息": [{{"字段": "...", "内容": "..."}}],
  "分类专属章节": [{{"章节名": "...", "概述": "...", "要点": ["..."], "代表实例": ["..."]}}],
  "中外术语对照": [{{"中文": "...", "外文": "...", "说明": "..."}}],
  "术语语义网络": {{
    "节点": [{{"术语": "...", "词频": 90, "中心性": 0.9, "层级": "核心/中间/边缘", "类别": "...", "说明": "..."}}],
    "边": [{{"源": "...", "目标": "...", "关系": "...", "共现强度": 0.8, "说明": "..."}}]
  }},
  "相关术语": [{{"关系": "...", "术语": "...", "说明": "..."}}],
  "学术提示与易混辨析": ["..."],
  "参考依据": ["..."],
  "配图搜索词": ["具体英文或中文实物短词"],
  "备选图片搜索词": ["..."],
  "图片描述": "..."
}}"""


def _render_term_entry(entry, term):
    st.markdown(
        f"""
    <div style="padding:24px;border-radius:16px;background:linear-gradient(135deg,#1f4e8c 0%,#2c7a7b 100%);color:white;margin-bottom:16px;">
        <div style="font-size:12px;opacity:0.85;letter-spacing:1px;">DISCIPLINE TERMINOLOGY / ENCYCLOPEDIA ENTRY</div>
        <div style="font-size:34px;font-weight:700;margin:4px 0;">{entry.get('术语', term)}</div>
        <div style="font-size:15px;opacity:0.92;">学科：{entry.get('学科', '')} ｜ 外文名：{entry.get('外文名', '')}</div>
        <div style="font-size:15px;margin-top:10px;">{entry.get('一句话定义', '')}</div>
    </div>""",
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2)
    with b1:
        if st.button("💾 保存术语条目", key=f"term_save_{safe_filename(term)}", use_container_width=True):
            path = save_json(TERM_DB, entry, term)
            st.success(f"已保存 → {path}")
    with b2:
        st.download_button(
            "⬇️ 下载术语 JSON",
            data=json.dumps(entry, ensure_ascii=False, indent=2),
            file_name=f"{safe_filename(term)}_term.json",
            mime="application/json",
            key=f"term_dl_{safe_filename(term)}",
            use_container_width=True,
        )

    st.markdown("### 🖼️ 术语配图")
    img_urls, used_terms = fetch_entry_images(entry, term, limit=4)
    if img_urls:
        cols = st.columns(min(len(img_urls), 4))
        for i, u in enumerate(img_urls[:4]):
            with cols[i]:
                st.image(u, caption=f"候选图 {i+1}", use_container_width=True)
        if entry.get("图片描述"):
            st.caption(f"配图说明：{entry.get('图片描述', '')}")
        st.caption(f"检索词：{safe_join(used_terms)} ｜ 来源：Wikimedia Commons")
    else:
        st.info(f"未检索到图片。图片描述：{entry.get('图片描述', '')}；搜索词：{safe_join(used_terms)}")

    st.markdown("### 📋 基本信息")
    info_rows = entry.get("基本信息", []) or []
    if info_rows:
        df_info = pd.DataFrame([{"字段": x.get("字段", ""), "内容": x.get("内容", "")} for x in info_rows if isinstance(x, dict)])
        st.dataframe(df_info, use_container_width=True, hide_index=True)

    st.markdown("### 🏛️ 分类专属章节")
    for sec in entry.get("分类专属章节", []) or []:
        if not isinstance(sec, dict):
            continue
        with st.expander(f"📌 {sec.get('章节名', '')}", expanded=True):
            if sec.get("概述"):
                st.markdown(sec["概述"])
            for pt in sec.get("要点", []) or []:
                st.markdown(f"- {pt}")
            if sec.get("代表实例"):
                st.info("代表实例：" + safe_join(sec["代表实例"]))

    st.markdown("### 🔗 相关术语与语义网络")
    plot_semantic_network(term, entry, title=f"“{term}”术语关系网络图", is_term=True)

    rels = entry.get("相关术语", []) or []
    if rels:
        st.markdown("**相关术语跳转**")
        for r in rels:
            if not isinstance(r, dict):
                continue
            w = r.get("术语") or r.get("词") or r.get("词目") or r.get("目标") or ""
            rel_type = r.get("关系", "相关术语")
            desc = r.get("说明", "")
            cols = st.columns([4, 1])
            cols[0].markdown(f"- **{rel_type}**：{w} —— {desc}")
            if w:
                if cols[1].button("查该术语", key=f"term_jump_{safe_filename(term)}_{safe_filename(w)}"):
                    st.session_state["term_query_input"] = w
                    st.session_state["term_pending"] = w
                    st.rerun()

    if entry.get("中外术语对照"):
        st.markdown("### 🌐 中外术语对照")
        st.dataframe(pd.DataFrame(entry["中外术语对照"]), use_container_width=True)

    if entry.get("学术提示与易混辨析"):
        st.warning("学者提示与易混辨析：\n- " + "\n- ".join(map(str, entry["学术提示与易混辨析"])))
    if entry.get("参考依据"):
        st.info("参考依据：" + safe_join(entry["参考依据"], "；"))


def render_terminology():
    st.title("🏛️ 学科术语查询")
    st.caption("类似百科/专业词典：按学科动态生成基本信息、分类专属章节、真实术语语义网络、配图与学者辨析。")
    init_state("term_query_input", "")
    st.write("💡 **快速示例：**")
    ex_cols = st.columns(6)
    examples = [("斗拱", "建筑"), ("应县木塔", "建筑"), ("非宾格动词", "语言学"), ("熵", "物理"), ("正当防卫", "法律"), ("长短期记忆网络", "计算机")]
    for i, (t, disc) in enumerate(examples):
        if ex_cols[i].button(t, key=f"term_ex_{i}"):
            st.session_state["term_query_input"] = t
            st.session_state["term_pending"] = t
            st.session_state["term_discipline"] = disc
            st.rerun()

    c1, c2 = st.columns([3, 2])
    with c1:
        term_input = st.text_input("输入学科术语：", placeholder="例如：斗拱、非宾格动词、熵、正当防卫", key="term_query_input")
    with c2:
        disciplines = ["自动识别", "建筑", "语言学", "计算机", "物理", "数学", "医学", "法律", "经济", "历史", "文学", "其他"]
        default_idx = 0
        if st.session_state.get("term_discipline") in disciplines:
            default_idx = disciplines.index(st.session_state["term_discipline"])
        discipline = st.selectbox("学科类别：", disciplines, index=default_idx, key="term_discipline_sel")

    query_btn = st.button("📚 查询术语", key="term_btn", type="primary")
    pending = st.session_state.pop("term_pending", None)

    target = pending if pending else (term_input.strip() if query_btn and term_input.strip() else None)
    if target:
        target = str(target).strip()
        cached = load_json(TERM_DB, target)
        if cached and cached.get("_schema_version") == 5:
            st.session_state["term_result"] = cached
            st.session_state["term_last"] = target
        else:
            with st.spinner(f"正在生成术语【{target}】的学科词条与语义网络..."):
                prompt = (
                    TERM_PROMPT.replace("{term}", target)
                    .replace("{discipline}", discipline if discipline != "自动识别" else "自动识别")
                    .replace("{language}", "中文为主")
                )
                res, err = call_llm_json(TERM_SYSTEM, prompt, temperature=0.2, max_tokens=6000)
                if err:
                    st.error(f"术语查询失败：{err}")
                else:
                    res["_schema_version"] = 5
                    st.session_state["term_result"] = res
                    st.session_state["term_last"] = target
                    save_json(TERM_DB, res, target)

    res = st.session_state.get("term_result")
    if res:
        st.success(f"术语条目生成完成：{st.session_state.get('term_last', '')}")
        _render_term_entry(res, st.session_state.get("term_last", ""))


# ============================================================
# 12. 主路由
# ============================================================
def main():
    if st.session_state.get("user_mode") is None:
        render_portal()
        return
    with st.sidebar:
        st.markdown(f"**当前模式**：{MODE_LABEL.get(st.session_state['user_mode'], '')}")
        if st.button("🏠 返回首页", key="sidebar_home"):
            st.session_state["user_mode"] = None
            st.rerun()
    mode = st.session_state["user_mode"]
    if mode == "general":
        render_general()
    elif mode == "learner":
        render_learner()
    elif mode == "translator":
        render_translator()
    elif mode == "intercultural":
        render_intercultural()
    elif mode == "cyber":
        render_cyber()
    elif mode == "dialect":
        render_dialect()
    elif mode == "terminology":
        render_terminology()


if __name__ == "__main__":
    main()