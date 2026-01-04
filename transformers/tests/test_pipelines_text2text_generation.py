import unittest

from .test_pipelines_common import MonoInputPipelineCommonMixin

class Text2TextGenerationPipelineTests(MonoInputPipelineCommonMixin, unittest.TestCase):
    pipeline_task = "text2text-generation"
    small_models = ["patrickvonplaten/t5-tiny-random"]  
    large_models = []  
    invalid_inputs = [4, "<mask>"]
    mandatory_keys = ["generated_text"]
