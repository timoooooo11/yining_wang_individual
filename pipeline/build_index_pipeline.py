import os
from indexing import IndexBuilder

def main():
    # 设定路径
    base_dir = os.path.dirname(__file__)
    json_path = os.path.join(base_dir, "../data/reformatted_gpt_o1_responses_with_labels.json")
    output_dir = os.path.join(base_dir, "../evaluation_results")
    os.makedirs(output_dir, exist_ok=True)

    # 初始化 indexer
    print("Initializing IndexBuilder with model: intfloat/e5-base")
    indexer = IndexBuilder(model_name="intfloat/e5-base")

    # 加载文档
    print("Loading documents from:", json_path)
    documents = indexer.load_documents(json_path)
    print(f"Loaded {len(documents)} documents.")

    # 构建索引
    print("Building FAISS index...")
    indexer.build_index(documents)
    print("Index successfully built.")

    # 保存索引与文档信息
    print("Saving index and metadata to:", output_dir)
    indexer.save_index(output_dir)
    indexer.save_texts_and_meta(documents, output_dir)
    print("All files saved to:", output_dir)

if __name__ == "__main__":
    main()