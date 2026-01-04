import re
import matplotlib.pyplot as plt
import os

log_paths = [
    "central.log",
    "central_0.log", 
    "central_4.log",
    "central_8.log", "central_12.log",
    "central_14.log", 
    "central_16.log", "central_17.log",
    "central_20.log", "central_21.log", 
    "central_24.log",
    "central_27.log",
    ]
for log_path in log_paths:
    
    with open(log_path, 'r') as file:
        log_lines = file.readlines()

    test_f1_values = []
    for line in log_lines:
        match = re.search(r'test_f1 = ([\d.]+)', line)
        if match:
            test_f1_values.append(float(match.group(1)))
    print(log_path, max(test_f1_values), test_f1_values.index(max(test_f1_values))+1, len(test_f1_values))
    
    rounds = list(range(1, len(test_f1_values) + 1))
    print(rounds, test_f1_values)

    num = 60
    rounds = rounds[:num]
    test_f1_values = test_f1_values[:num]
    plt.plot(rounds, test_f1_values, marker='o', ms=2, label=log_path)
    plt.legend()
    plt.xlabel('Round')
    plt.ylabel('Test F1 Score')
    plt.title('Test F1 Score over Rounds')
    plt.grid(True)
    plt.savefig(f"{os.path.splitext(log_path)[0]}.pdf", format="pdf")
