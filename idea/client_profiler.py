import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError("EELORA_HOME环境变量未设置。")
sys.path.append(EELORA_HOME)
print(sys.path)
import time
import logging
import threading

from flask import Flask, request, jsonify

from base_client import ClientBase, lora_train_client
from base import Base


class Client(ClientBase):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)


logging.basicConfig(level=logging.INFO, format='%(asctime)s')
logger = logging.getLogger("client_profiler")
app = Flask(__name__)
local_model = None
mutex = threading.Lock()

@app.route('/time', methods=['POST'])
def handle_time_request():
    try:
        data = request.get_json()
        selected_modules = data.get('selected_modules')
        rank = data.get('rank')
        args = data.get('args')
    except Exception as e:
        return jsonify({"error": f"Invalid JSON format: {e}"}), 400

    mutex.acquire()
    if local_model is None:
        base = Base(args, rank, logger, None)
        base.init_model(is_server=True)
        base.init_lora_model(selected_modules)
        local_model = base.model

    client = Client(args, rank, logger, None)
    client.lora_ft_selected_matrices(selected_modules, local_model)
    
    start_time = time.time()
    lora_train_client(client, local_model, 0)
    end_time = time.time()
    computation_time = end_time - start_time
    communication_time = (2 * client.get_trainable_parameters_bytes_count(local_model) / pow(1024, 2)) / (client.profile['communication'] / 8 / 1024)

    # 5. 构建并返回响应
    response = {
        "communication_time": communication_time,
        "computation_time": computation_time,
    }
    
    mutex.release()
    
    return jsonify(response), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=20000, debug=False)

