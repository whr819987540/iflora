nohup tensorboard --logdir  --port 8080 --bind_all > tensorboard.log 2>&1 &
tensorboard --logdir ./idea/logs --port 10000
tensorboard --logdir ./ --port 11000
2025_01_21_10_28_39