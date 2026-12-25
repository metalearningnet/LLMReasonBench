from preprocess import JsonDataset
from generator import DatasetGenerator

class AIME23Generator(DatasetGenerator):
    pass

class AIME23(JsonDataset):
    INSTRUCTION = "Solve the following math word problem. Show your reasoning step by step, then provide the final numerical answer."
