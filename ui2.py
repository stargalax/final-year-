import gradio as gr
import io, base64, json
import networkx as nx
import matplotlib.pyplot as plt
from text import retrieve_text      # your FAISS retriever
from kg import GraphRetriever       # your Neo4j retriever
import os, textwrap
from rapidfuzz import fuzz
from groq import Groq


import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()

# Get API key from environment
api_key = os.getenv("GROQ_API_KEY")

# Create client
client = Groq(api_key=api_key)

MODEL_NAME = "groq/compound-mini"

# -------------------------------
# 🔹 Neo4j Setup
# -------------------------------
graph_retriever = GraphRetriever("bolt://localhost:7687", "neo4j", "neo4jtest")

# -------------------------------
# 🔹 Knowledge Graph Visualization
# -------------------------------
# def draw_subgraph(edges):
#     if not edges:
#         return "<p><b>No related nodes found in KG.</b></p>"

#     G = nx.DiGraph()
#     rel_types = list({e["relation"] for e in edges if e.get("relation")})
#     if len(rel_types) > 4:
#         rel_types = rel_types[:4]
#         edges = [e for e in edges if e.get("relation") in rel_types]

#     for e in edges:
#         subj = e["subject"]
#         rel = e.get("relation", "RELATED_TO")
#         objs = [o.strip() for o in e["object"].split(";")] if e.get("object") else []

#         if len(objs) > 2:
#             cluster_node = f"{rel} (Group)"
#             G.add_node(subj, color="#b3d9ff", size=900)
#             G.add_node(cluster_node, color="#ffd699", size=650)
#             G.add_edge(subj, cluster_node, label=rel)
#             for obj in objs[:5]:
#                 G.add_node(obj, color="#ffcccb", size=550)
#                 G.add_edge(cluster_node, obj, label="")
#         else:
#             for obj in objs:
#                 G.add_node(subj, color="#b3d9ff", size=900)
#                 G.add_node(obj, color="#ffcccb", size=550)
#                 G.add_edge(subj, obj, label=rel)

#     pos = nx.spring_layout(G, k=1.8, iterations=150, seed=42)
#     plt.figure(figsize=(8, 5))
#     node_colors = [G.nodes[n].get("color", "#cce5ff") for n in G.nodes()]
#     node_sizes = [G.nodes[n].get("size", 700) for n in G.nodes()]
#     nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95)
#     nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>', width=1.0, edge_color="#777", alpha=0.7)

#     wrapped_labels = {n: "\n".join(textwrap.wrap(n, width=18)) for n in G.nodes()}
#     font_sizes = {n: max(5, 9 - wrapped_labels[n].count("\n")) for n in G.nodes()}
#     for n, label in wrapped_labels.items():
#         nx.draw_networkx_labels(G, pos, labels={n: label}, font_size=font_sizes[n], font_weight="semibold")

#     edge_labels = nx.get_edge_attributes(G, 'label')
#     edge_labels_wrapped = {k: "\n".join(textwrap.wrap(v, width=14)) for k, v in edge_labels.items()}
#     nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_wrapped, font_color='darkred', font_size=5)

#     plt.axis("off")
#     plt.tight_layout()
#     buf = io.BytesIO()
#     plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
#     plt.close()
#     buf.seek(0)
#     img_b64 = base64.b64encode(buf.read()).decode("utf-8")
#     return f"<img src='data:image/png;base64,{img_b64}' style='border-radius:12px; box-shadow:0 0 10px rgba(0,0,0,0.3); max-width:100%;'/>"


def draw_subgraph(edges):
    if not edges:
        return "<p><b>No related nodes found in KG.</b></p>"

    import matplotlib.pyplot as plt
    import networkx as nx
    import io, base64, textwrap

    # --- Limit the number of relation groups to keep visuals clean
    rel_types = list({e["relation"] for e in edges})
    if len(rel_types) > 4:
        rel_types = rel_types[:4]  # show top 4 relation groups
        edges = [e for e in edges if e["relation"] in rel_types]

    G = nx.DiGraph()

    # --- Build grouped graph
    for e in edges:
        subj = e["subject"]
        rel = e.get("relation", "RELATED_TO")
        objs = [o.strip() for o in e["object"].split(";")] if e.get("object") else []

        # Smaller grouped layout
        if len(objs) > 2:
            cluster_node = f"{rel} (Group)"
            G.add_node(subj, color="#b3d9ff", size=900)
            G.add_node(cluster_node, color="#ffd699", size=650)
            G.add_edge(subj, cluster_node, label=rel)

            for obj in objs[:5]:  # cap at 5 to avoid overflow
                G.add_node(obj, color="#ffcccb", size=550)
                G.add_edge(cluster_node, obj, label="")
        else:
            for obj in objs:
                G.add_node(subj, color="#b3d9ff", size=900)
                G.add_node(obj, color="#ffcccb", size=550)
                G.add_edge(subj, obj, label=rel)

    # --- Layout (spread nodes better)
    #pos = nx.spring_layout(G, k=1.6, iterations=120, seed=42)
    #pos = nx.spring_layout(G, k=1.8, iterations=150, seed=42)
    pos = nx.spring_layout(G, k=2.8, iterations=200, seed=42)
    import numpy as np

    # --- Compute graph center
    center = np.mean(list(pos.values()), axis=0)

    # --- Maximum allowed radius
    max_radius = 2.5   # Adjust this (2–3 works well)

    for node, p in pos.items():
        vector = p - center
        distance = np.linalg.norm(vector)

        if distance > max_radius:
            pos[node] = center + (vector / distance) * max_radius


    #plt.figure(figsize=(8, 5))
    plt.figure(figsize=(12, 8))

    # node_colors = [G.nodes[n].get("color", "#cce5ff") for n in G.nodes()]
    # node_sizes = [G.nodes[n].get("size", 800) for n in G.nodes()]
    node_colors = [G.nodes[n].get("color", "#cce5ff") for n in G.nodes()]
    node_sizes = [G.nodes[n].get("size", 700) for n in G.nodes()]  # reduced slightly

    # nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95)
    # nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>', width=1.1, edge_color="#777", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>', width=1.0, edge_color="#777", alpha=0.7)

    # --- Label Wrapping & Font Adjustments
    # wrapped_labels = {n: "\n".join(textwrap.wrap(n, width=16)) for n in G.nodes()}
    # font_sizes = {n: max(6, 11 - wrapped_labels[n].count("\n")) for n in G.nodes()}
    wrapped_labels = {n: "\n".join(textwrap.wrap(n, width=18)) for n in G.nodes()}
    #font_sizes = {n: max(5, 9 - wrapped_labels[n].count("\n")) for n in G.nodes()}  # reduced font range
    font_sizes = {n: max(8, 14 - wrapped_labels[n].count("\n")) for n in G.nodes()}

    for n, label in wrapped_labels.items():
        nx.draw_networkx_labels(G, pos, labels={n: label}, font_size=font_sizes[n], font_weight="semibold")

    # --- Edge labels (small, muted)
    # edge_labels = nx.get_edge_attributes(G, 'label')
    # edge_labels_wrapped = {k: "\n".join(textwrap.wrap(v, width=12)) for k, v in edge_labels.items()}
    # nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_wrapped, font_color='darkred', font_size=6)
    edge_labels = nx.get_edge_attributes(G, 'label')
    edge_labels_wrapped = {k: "\n".join(textwrap.wrap(v, width=14)) for k, v in edge_labels.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels_wrapped, font_color='darkred', font_size=12)

    plt.axis("off")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close()
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return f"<img src='data:image/png;base64,{img_b64}' style='border-radius:12px; box-shadow:0 0 10px rgba(0,0,0,0.3); max-width:100%;'/>"

# -------------------------------
# 🔹 Answer + Graph with KG + Docs
# -------------------------------
def answer_and_graph(query):
    # Retrieve the knowledge graph edges and document texts
    edges_all = graph_retriever.query_graph(query)
    docs = retrieve_text(query, k=3)
    edges_all = edges_all[:15]  # limit to top 15 relations

    # Construct the knowledge graph facts and document texts for the prompt
    #kg_text = json.dumps(edges_all, indent=2)
    kg_text = "\n".join(
    f"{e['subject']} — [{e['relation']}] → {e['object']}"
    for e in edges_all)

    #doc_texts = [d['text'] for d in docs if 'text' in d]
    doc_texts = [
    d['text'][:500]  # first 500 characters only
    for d in docs if 'text' in d]


    # Update the prompt with clear KG priority
    prompt = f"""
    You are an expert financial assistant.

    **Always prioritize the Knowledge Graph (KG) facts** when answering questions. If the KG provides sufficient information, **use it exclusively**.
    The documents provided below are secondary and should only be used to add further context or details when the KG does not provide sufficient information.

    **Do not contradict or replace KG facts with the documents.** Use documents only for extra information if the KG lacks full coverage.

    Each fact in the Knowledge Graph follows this structure:
    (subject) — [relation] → (object)

    === KNOWLEDGE GRAPH FACTS ===
    {kg_text}

    === DOCUMENTS ===
    {doc_texts}

    Question: {query}

    Answer concisely based on the Knowledge Graph facts. If the KG lacks details, refer to the documents only for additional context.
    """

    # Use Groq to generate the response based on the prompt
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_completion_tokens=400,
        top_p=1
    )

    # Get the answer from Groq model
    answer = completion.choices[0].message.content.strip()

    # Try to identify the main entity related to the query in the KG (for graph filtering)
    main_entity = None
    for e in edges_all:
        subj, obj = e["subject"], e["object"]
        if fuzz.token_sort_ratio(subj.lower(), query.lower()) > 75 or fuzz.token_sort_ratio(obj.lower(), query.lower()) > 75:
            main_entity = subj if fuzz.token_sort_ratio(subj.lower(), query.lower()) > fuzz.token_sort_ratio(obj.lower(), query.lower()) else obj
            break

    # Filter the KG edges based on the main entity
    filtered_edges = [e for e in edges_all if main_entity in (e["subject"], e["object"])] if main_entity else [e for e in edges_all if e.get("relation")]

    # Generate the visualization of the filtered KG
    graph_html = draw_subgraph(filtered_edges)

    # Sources: Display sources from the KG first, then from the documents
    kg_sources = [e.get("source", "").strip() for e in filtered_edges if e.get("source")]
    doc_sources = [d.get("source", "Document") for d in docs]
    all_sources = [f"[KG] {s}" for s in kg_sources if s] + [f"[DOC] {s}" for s in doc_sources if s]
    sources_text = "\n".join(all_sources) or "No sources available."

    # Return the answer along with the KG visualization and sources
    final_output = f"{answer}\n\n=== SOURCES ===\n{sources_text}"
    return final_output, graph_html

# -------------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 💬 Explainable Financial Assistant")
    q = gr.Textbox(label="Ask your question", placeholder="e.g., What are the benefits of Kalaignar Kaivinai Thittam?")
    btn = gr.Button("Click to get answers!")
    ans = gr.Textbox(label="Answer with Sources", lines=8)
    graph = gr.HTML(label="Knowledge Graph Visualization")

    btn.click(fn=answer_and_graph, inputs=q, outputs=[ans, graph])

demo.launch()
