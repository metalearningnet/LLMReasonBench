"""Shared answer-cleaning pipeline used by both the CLI evaluator (eval.py)
and the training-loop evaluator (training/lm.py), so their accuracy numbers
are computed identically.
"""

import re

from config import COT_TOKEN_NAMES


def general_cleaning(text: str) -> str:
    if not text:
        return text

    conversational_patterns = [
        (r'Okay,\s*let\'s see\s*', ''),
        (r'Let me think\s*', ''),
        (r'Hmm,\s*', ''),
        (r'Wait,\s*', ''),
        (r'Well,\s*', ''),
        (r'So,\s*', ''),
        (r'Now,\s*', ''),
        (r'First,\s*', ''),
        (r'Next,\s*', ''),
        (r'Then,\s*', ''),
        (r'Finally,\s*', ''),
        (r'In summary,\s*', ''),
        (r'To summarize,\s*', '')
    ]

    for pattern, replacement in conversational_patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    if COT_TOKEN_NAMES:
        for token in COT_TOKEN_NAMES:
            patterns_to_fix = [
                (rf'<{re.escape(token)}>\s*:\s*', f'<{token}>: '),
                (rf'<{re.escape(token)}>:\s+', f'<{token}>: '),
                (rf'<{re.escape(token)}>:(?!\s)', f'<{token}>: ')
            ]
            for pattern, replacement in patterns_to_fix:
                text = re.sub(pattern, replacement, text)

    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        is_cot_line = False
        if COT_TOKEN_NAMES:
            for token in COT_TOKEN_NAMES:
                if line.startswith(f'<{token}>:'):
                    is_cot_line = True
                    if ': ' in line:
                        parts = line.split(': ', 1)
                        if len(parts) == 2:
                            tag, content = parts
                            content = re.sub(r'\s+', ' ', content).strip()
                            line = f'{tag}: {content}'
                    break

        if not is_cot_line:
            line = re.sub(r'\s+', ' ', line).strip()

        cleaned_lines.append(line)

    return '\n'.join(cleaned_lines)


def clean_math_content(text: str) -> str:
    if not text:
        return text

    boxed_pattern = r'\\boxed\{([^}]+)\}'
    boxed_match = re.search(boxed_pattern, text)
    if boxed_match:
        return boxed_match.group(1).strip()

    math_patterns = [
        r'\$\$([^$]+)\$\$',
        r'\$([^$]+)\$',
        r'\\\[([^\]]+)\\\]',
        r'\\begin\{equation\}(.+?)\\end\{equation\}'
    ]

    for pattern in math_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            last_math = matches[-1].strip()
            last_math = re.sub(r'\s+', ' ', last_math)
            return last_math

    math_answer_patterns = [
        r'=\s*([\d\.\+\-\*/\(\)\s]+)(?=[\s\.\n]|$)',
        r'is\s*([\d\.\+\-\*/\(\)\s]+)(?=[\s\.\n]|$)'
    ]

    for pattern in math_answer_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            answer = re.sub(r'\s+', '', answer)
            return answer

    return text


def clean_multiple_choice_content(text: str) -> str:
    if not text:
        return text

    choice_patterns = [
        r'[\(\[]?\s*([A-G])\s*[\)\]]',
        r'Answer:\s*([A-G])',
        r'Option\s*([A-G])',
        r'Choice\s*([A-G])'
    ]

    for pattern in choice_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    lines = text.split('\n')
    for line in reversed(lines):
        line = line.strip()
        if re.match(r'^[A-G][\.\)]\s*', line):
            return line[0].upper()

    return text


def clean_code_content(text: str) -> str:
    if not text:
        return text

    code_block_pattern = r'```(?:\w+)?\s*\n(.*?)\n```'
    code_blocks = re.findall(code_block_pattern, text, re.DOTALL)

    if code_blocks:
        return code_blocks[-1].strip()

    lines = text.split('\n')
    code_lines = []

    for line in lines:
        line = line.strip()
        if any(pattern in line for pattern in
               ['def ', 'return ', 'print(', 'import ', 'from ', 'class ']):
            code_lines.append(line)

    if code_lines:
        return '\n'.join(code_lines[-3:])

    return text


def dataset_specific_cleaning(text: str, dataset_type: str) -> str:
    if not text:
        return text

    has_math_indicators = any(indicator in text.lower() for indicator in
                              ['$', '\\boxed', 'sqrt', 'frac', '^', 'pi', 'equation'])

    has_multiple_choice = any(pattern in text for pattern in
                              ['A)', 'B)', 'C)', 'D)', 'E)', 'F)', 'G)', 'H)', 'I)', 'J)', 'K)',
                               'A.', 'B.', 'C.', 'D.', 'E.', 'F.', 'G.', 'H.', 'I.', 'J.', 'K.'])

    has_code = any(pattern in text for pattern in
                   ['def ', 'class ', 'import ', 'print(', 'return ', 'function'])

    if has_math_indicators:
        text = clean_math_content(text)

    if has_multiple_choice:
        text = clean_multiple_choice_content(text)

    if has_code:
        text = clean_code_content(text)

    return text


def extract_via_structured_patterns(text: str) -> str:
    # Markdown-bold final answer first: **$9.60** / **140** / **1,450**.
    # The last bold number is usually the final answer (intermediate values
    # also use bold, but the final one comes last).
    bold_nums = re.findall(r'\*\*\s*\$?([\d\.,]+)\s*\*\*', text)
    if bold_nums:
        answer = bold_nums[-1].strip()
        answer = re.sub(r'[\.\,\;\:\!\?]*$', '', answer)
        return answer

    patterns = [
        (r'Answer:\s*([^\n\.]+)', 1),
        (r'The answer is:\s*([^\n\.]+)', 1),
        (r'Final answer:\s*([^\n\.]+)', 1),
        (r'Solution:\s*([^\n\.]+)', 1),
        (r'Result:\s*([^\n\.]+)', 1),
        (r'Therefore,\s*([^\n\.]+)', 1),
        (r'Thus,\s*([^\n\.]+)', 1),
        (r'Hence,\s*([^\n\.]+)', 1),
        (r'So,\s*([^\n\.]+)', 1)
    ]

    for pattern, group in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            answer = match.group(group).strip()
            answer = re.sub(r'[\.\,\;\:\!\?]*$', '', answer)
            return answer

    return ""


def extract_via_keywords(text: str) -> str:
    lines = text.split('\n')
    answer_lines = []

    answer_keywords = ['answer', 'result', 'solution', 'final', 'therefore',
                       'thus', 'hence', 'equals', 'is', 'are', 'gives']

    for line in lines:
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in answer_keywords):
            for keyword in answer_keywords:
                if keyword in line_lower:
                    parts = re.split(keyword, line_lower, maxsplit=1, flags=re.IGNORECASE)
                    if len(parts) > 1:
                        answer = parts[1].strip()
                        answer = re.sub(r'^[:\s]*', '', answer)
                        if answer:
                            answer_lines.append(answer)
                    break

    if answer_lines:
        return answer_lines[-1]

    return ""


def extract_via_numeric_patterns(text: str) -> str:
    numeric_patterns = [
        r'=\s*([\d\.]+)',
        r'is\s*([\d\.]+)',
        r'are\s*([\d\.]+)',
        r'equals\s*([\d\.]+)',
        r'gives\s*([\d\.]+)'
    ]

    for pattern in numeric_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1]

    numbers = re.findall(r'-?\d+\.?\d*', text)
    if numbers:
        last_num = numbers[-1]
        num_pos = text.rfind(last_num)
        if num_pos >= 0:
            context_start = max(0, num_pos - 30)
            context_end = min(len(text), num_pos + len(last_num) + 30)
            context = text[context_start:context_end].lower()

            if any(indicator in context for indicator in
                   ['answer', 'result', 'solution', '=', 'is', 'are', 'equals']):
                return last_num

    return ""


def extract_via_final_line(text: str) -> str:
    lines = [line.strip() for line in text.split('\n') if line.strip()]

    if not lines:
        return ""

    last_line = lines[-1]

    if len(last_line.split()) <= 10:
        last_line = re.sub(r'^(Answer|Result|Solution|Final):?\s*', '',
                           last_line, flags=re.IGNORECASE)
        return last_line

    return ""


def extract_likely_answer(text: str, dataset_type: str) -> str:
    if not text:
        return text

    extraction_strategies = [
        extract_via_structured_patterns,
        extract_via_keywords,
        extract_via_numeric_patterns,
        extract_via_final_line
    ]

    for strategy in extraction_strategies:
        extracted = strategy(text)
        if extracted and extracted.strip():
            return extracted.strip()

    if len(text) > 200:
        return text[-100:].strip()

    return text.strip()


def clean_for_scoring(text: str, dataset_type: str) -> str:
    """Full cleaning pipeline shared by CLI and training-loop evaluation."""
    if not text or not text.strip():
        return ""
    text = text.strip()

    # Bold-number final answer first: **$140** / **140** / **1,450**. Extract it
    # before math cleaning, which can mangle currency dollar signs ($...$) and
    # truncate the answer (the last bold number is the final answer).
    bold_nums = re.findall(r'\*\*\s*\$?([\d\.,]+)\s*\*\*', text)
    if bold_nums:
        answer = bold_nums[-1].strip()
        answer = re.sub(r'[\.\,\;\:\!\?]*$', '', answer)
        return answer

    text = general_cleaning(text)
    text = dataset_specific_cleaning(text, dataset_type)
    text = extract_likely_answer(text, dataset_type)
    return text
