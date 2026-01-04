import os
LLM_HOME = os.environ.get("LLM_HOME")

import evaluate
import re

class Evaluator:
    def __init__(self) -> None:
        eval_home = os.path.join(LLM_HOME, "evaluate/metrics")
        self.em_metric = evaluate.load(os.path.join(eval_home, "exact_match"))
        self.f1_metric = evaluate.load(os.path.join(eval_home, "f1"))
        self.bleu_metric = evaluate.load(os.path.join(eval_home, "bleu"))
        self.rouge_metric = evaluate.load(os.path.join(eval_home, "rouge"))
        
    @staticmethod
    def clean_text(text:str):
        
        text = text.lower()

        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def get_em(self, predictions, references):
        """
            averaged over all examples
        """
        return self.em_metric.compute(predictions=predictions, references=references)
    
    def get_f1(self, predictions, references):
        """
            averaged over all examples
        """
        result = []
        for prediction, reference in zip(predictions, references):
            pred_tokens = prediction.split()
            refer_tokens = reference.split()
            
            if len(pred_tokens) == 0 or len(refer_tokens) == 0:
                f1 = int(pred_tokens == refer_tokens)
            else:
                common_tokens = set(pred_tokens) & set(refer_tokens)
                
                if len(common_tokens) == 0:
                    f1 = 0
                else:
                    prec = len(common_tokens) / len(pred_tokens)
                    rec = len(common_tokens) / len(refer_tokens)
                    f1 = 2 * (prec * rec) / (prec + rec)
            result.append(f1)
        return sum(result) / len(result)

    def get_bleu(self, predictions, references):
        """
            on the whole corpus
        """
        return self.bleu_metric.compute(predictions=predictions, references=references)

    def get_rouge(self, predictions, references):
        """
            averaged over all examples
        """

        return self.rouge_metric.compute(predictions=predictions, references=references)

if __name__ == "__main__":
    evaluator = Evaluator()

    result = evaluator.get_rouge(["hello"], ["hello world"])
    result = evaluator.get_rouge(["hello"], ["hello"])
    result = evaluator.get_rouge(["hello", "hello"], ["hello", "hello world"])
