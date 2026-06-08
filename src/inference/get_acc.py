
import json
import os
import sys
if __name__ == "__main__":
    dataset_name =  "mnist"
    folder_path = os.path.abspath('result/'+dataset_name)
    file_name = "test_logit_20_a=2.0_dp=20.0.json"
    with open(folder_path + "/" + file_name, "r", encoding="utf-8") as f:
        data = json.load(f)

    y_data = []
    x_data = None
    for i in range(100):
        correct_num = 0
        total_num = 0
        for j in range(20):
            rel = data[j]
            test_rel = rel["model test acc"]

            x_data = list(test_rel.keys())
            x_data = [int(value) for value in x_data]
            correct_num += test_rel[str(i)]["before"]["test"]["correct"]
            total_num += test_rel[str(i)]["before"]["test"]["size"]


            # y_data = [test_rel[str(i)]["before"]["test"]["correct"] / test_rel[str(i)]["before"]["test"]["size"] for key in x_data]
        y_data.append(correct_num / total_num)
    print(y_data)  
    