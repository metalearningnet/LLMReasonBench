from preprocess import JsonDataset
from generator import DatasetGenerator

class AMC23Generator(DatasetGenerator):
    pass

class AMC23(JsonDataset):
    INSTRUCTION = "Solve the following math word problem. Show your reasoning step by step, then provide the final numerical answer."
