from pipeline.build_query_pipeline import build_query_pipeline

def main():
    print("QA system is ready. Type your question. Type 'exit' or 'quit' to stop.")

    pipe = build_query_pipeline()

    while True:
        query = input("Enter your question: ")
        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            result = pipe.run(query=query)
            if "answers" in result and result["answers"]:
                print("Answer:", result["answers"][0])
            else:
                print("No answer returned.")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()