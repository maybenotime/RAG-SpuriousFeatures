class EntailmentLlama3():
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def check_entailment(self, text1, text2):
        instructions_template = f"""Consider the two passages below.\nPremise: {text1}\nHypothesis: {text2}\n\
Does the premise semantically entail the hypothesis? Answer with 'entailment' if they are paraphrases,\
'contradiction' if they have opposing meanings, or 'neutral' if they are neither. Response:"""
        messages = [
        {"role": "user", "content": instructions_template},
        ]
        prompts = self.tokenizer.apply_chat_template(messages, tokenize=False)
        return prompts