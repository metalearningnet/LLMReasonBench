# 'memory' / 'reason' delimiters implement the MEM&REA baseline:
#   Jin et al., "Disentangling Memory and Reasoning Ability in Large Language Models"
#   (ACL 2025). These tokens separate knowledge retrieval (<memory>) from logical
#   reasoning (<reason>). Selected via parameter_efficient_mode = lora-cog-frozen / lora-cog-tuned.
COT_TOKENS = {
    'memory': {
        'description': 'Extract and state ONLY the given facts, numbers, or formulas from the problem statement.',
        'prerequisite': True # Generate these steps first and use as context for the rest
    },
    'reason': {
        'description': 'Explain the reasoning process to derive the answer, using facts from the prerequisite memory steps and logic.'
    }
}

END_MARK = True # True: <token> content </token> | False: <token>: content

# 'lora-cog-plan' mode: number of learnable planning tokens prepended to the input.
PLANNING_NUM_TOKENS = 4
