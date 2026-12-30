
from retrieval import load_vector_store, retrieve_chunks


# -----------------------------------------
# 1. TEST DATASET
# -----------------------------------------

TEST_CASES = [
    {
        "question": "When will admissions open?",
        "expected_text": "Admission har saal March aur September mein khulte hain.",
        "category": "English"
    },
    {
        "question": "which date admission will open?",
        "expected_text": "Admission har saal March aur September mein khulte hain.",
        "category": "English paraphrase"
    },
    {
        "question": "admission kb open hoo gay",
        "expected_text": "Admission har saal March aur September mein khulte hain.",
        "category": "Roman Urdu"
    },
    {
        "question": "admission kab khulte hain?",
        "expected_text": "Admission har saal March aur September mein khulte hain.",
        "category": "Roman Urdu"
    },
    {
        "question": "Class 9 ki monthly fees kitni hai?",
        "expected_text": "Class 9 aur 10 ki mahana fees 4,000 rupay hai.",
        "category": "English + Roman Urdu"
    },
    {
        "question": "9th class ke fee kia hai",
        "expected_text": "Class 9 aur 10 ki mahana fees 4,000 rupay hai.",
        "category": "Roman Urdu"
    },
    {
        "question": "11 class ke fee btao",
        "expected_text": "Class 11 aur 12 ki mahana fees 5,500 rupay hai.",
        "category": "Roman Urdu"
    },
    {
        "question": "What is the monthly fee for class 11?",
        "expected_text": "Class 11 aur 12 ki mahana fees 5,500 rupay hai.",
        "category": "English"
    },
    {
        "question": "Admission fee kitni hai?",
        "expected_text": "Admission fee 2,000 rupay hai, sirf ek dafa.",
        "category": "Roman Urdu"
    },
    {
        "question": "What documents are required for admission?",
        "expected_text": "B-Form ki copy, pichli class ka result aur 2 tasveerein.",
        "category": "English"
    },

{
    "question": "Is the office available on Sundays?",
    "expected_text": "Office Monday se Saturday, dopahar 2 se raat 8 baje tak khula hota hai.",
    "category": "English - Office"
},
{
    "question": "Do you offer computer science?",
    "expected_text": "Math, Physics, Chemistry, Biology, English aur Computer.",
    "category": "English - Subjects"
},
{
    "question": "Can I attend a free trial before joining?",
    "expected_text": "2 din ki free demo class milti hai.",
    "category": "English - Demo"
},
{
    "question": "Is MDCAT preparation available in August?",
    "expected_text": "ECAT aur MDCAT ki tayyari May se July tak hoti hai.",
    "category": "English - MDCAT"
},
{
    "question": "inter walon ki fee kitni hai?",
    "expected_text": "Class 11 aur 12 ki mahana fees 5,500 rupay hai.",
    "category": "Roman Urdu - Intermediate"
},
{
    "question": "do bachon ki fee mein kitni kami hogi?",
    "expected_text": "Doosre bachay ki mahana fees par 10 percent discount hai.",
    "category": "Roman Urdu - Sibling discount"
}

]


# -----------------------------------------
# 2. EVALUATION FUNCTION
# -----------------------------------------

def evaluate_retrieval(vector_store, test_cases, top_k=5):

    total_queries = len(test_cases)

    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0

    reciprocal_ranks = []

    print("\n" + "=" * 60)
    print("          RETRIEVAL EVALUATION")
    print("=" * 60)

    for index, test in enumerate(test_cases, start=1):

        question = test["question"]
        expected_text = test["expected_text"]

        results = retrieve_chunks(
            vector_store=vector_store,
            query=question,
            top_k=top_k
        )

        # Find the rank of the expected chunk
        correct_rank = None

        print("\n" + "-" * 60)
        print(f"TEST CASE: {index}")
        print(f"Category: {test['category']}")
        print(f"Question: {question}")

        for rank, result in enumerate(results, start=1):

            content = result["content"]
            distance = result["distance"]

            print(f"\nResult {rank}")
            print(f"Distance: {distance:.4f}")
            print(f"Content: {content[:250]}")

            if expected_text.lower() in content.lower():
                correct_rank = rank

        # Calculate evaluation metrics
        if correct_rank is not None:

            reciprocal_ranks.append(1 / correct_rank)

            if correct_rank <= 1:
                hit_at_1 += 1

            if correct_rank <= 3:
                hit_at_3 += 1

            if correct_rank <= 5:
                hit_at_5 += 1

            print(f"\nRESULT: PASS")
            print(f"Correct chunk rank: {correct_rank}")

        else:

            reciprocal_ranks.append(0)

            print("\nRESULT: FAIL")
            print("Correct chunk was not found in retrieved results.")

    # -----------------------------------------
    # 3. FINAL METRICS
    # -----------------------------------------

    mrr = sum(reciprocal_ranks) / total_queries

    print("\n" + "=" * 60)
    print("             FINAL EVALUATION")
    print("=" * 60)

    print(f"Total queries: {total_queries}")

    print(
        f"Hit Rate @1: {hit_at_1}/{total_queries} "
        f"({hit_at_1 / total_queries * 100:.2f}%)"
    )

    print(
        f"Hit Rate @3: {hit_at_3}/{total_queries} "
        f"({hit_at_3 / total_queries * 100:.2f}%)"
    )

    print(
        f"Hit Rate @5: {hit_at_5}/{total_queries} "
        f"({hit_at_5 / total_queries * 100:.2f}%)"
    )

    print(f"MRR: {mrr:.4f}")

    print("=" * 60)


# -----------------------------------------
# 4. MAIN
# -----------------------------------------

if __name__ == "__main__":

    vector_store = load_vector_store()

    evaluate_retrieval(
        vector_store=vector_store,
        test_cases=TEST_CASES,
        top_k=5
    )
