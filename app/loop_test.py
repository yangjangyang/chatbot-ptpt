import requests
import time
import csv

questions = open(
    "test_questions.txt",
    encoding="utf-8"
).read().splitlines()


total = len(questions)
success = 0

results = []

start_all = time.time()


for i, q in enumerate(questions, 1):

    start = time.time()

    try:
        r = requests.post(
            "http://127.0.0.1:8000/chat",
            json={"message": q}
        )

        data = r.json()

        answer = data.get(
            "reply",
            ""
        )

        response_time = time.time() - start


        if len(answer) > 10:
            status = "PASS"
            success += 1
        else:
            status = "FAIL"


        print(
            i,
            status,
            round(response_time,3),
            "sec"
        )


        results.append([
            q,
            answer,
            response_time,
            status
        ])


    except Exception as e:

        results.append([
            q,
            str(e),
            0,
            "ERROR"
        ])



accuracy = success / total * 100

total_time = time.time() - start_all


with open(
    "test_result.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Question",
        "Answer",
        "Response Time",
        "Status"
    ])

    writer.writerows(results)



print("================")
print("Total:", total)
print("Pass:", success)
print("Accuracy:", accuracy,"%")
print("Total Time:",total_time)