import pandas as pd 

from model.fed_transformers.classification import ClassificationModel, MultiLabelClassificationModel

train_data = [
    ["Example sentence belonging to class 1", 1],
    ["Example sentence belonging to class 0", 0],
]
train_df = pd.DataFrame(train_data)

eval_data = [
    ["Example eval sentence belonging to class 1", 1],
    ["Example eval sentence belonging to class 0", 0],
]
eval_df = pd.DataFrame(eval_data)

model_type, model_name =   ("distilbert", "distilbert-base-uncased")

model = ClassificationModel(
    model_type,
    model_name,
    use_cuda=False,
    args={"no_save": True, "reprocess_input_data": True, "overwrite_output_dir": True},
)

model.train_model(train_df)

result, model_outputs, wrong_predictions = model.eval_model(eval_df)
