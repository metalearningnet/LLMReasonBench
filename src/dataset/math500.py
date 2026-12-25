from preprocess import JsonDataset
from generator import DatasetGenerator

class MATH500Generator(DatasetGenerator):
    pass

class MATH500(JsonDataset):
    INSTRUCTION = "Solve the following math word problem. Show your reasoning step by step, then provide the final numerical answer."
