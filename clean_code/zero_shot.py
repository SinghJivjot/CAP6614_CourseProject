from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration
import torch
from qwen_vl_utils import process_vision_info
import json
from tqdm import tqdm
import random
import re


MODEL_PATH = 'Qwen/Qwen2-VL-2B-Instruct'
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map='cuda'
)
processor = Qwen2VLProcessor.from_pretrained(MODEL_PATH)

modality = 'OCT (Optical Coherence Tomography'
train_json_path = f"./Splits/modality/train/{modality}_train.json"

with open(train_json_path, "r") as f:
    train_data = json.load(f)

test_json_path = f"./Splits/modality/test/{modality}_test.json"
with open(test_json_path, "r") as f:
    test_data = json.load(f)
    
seed = 42
test_data_subset = random.Random(seed).sample(test_data, 100)

images_relative_path_prefix = '../GMAI___OmniMedVQA/raw/OmniMedVQA/'


def qwen_inference(
        model,
        processor,
        test_data,
        system_prompt,
        question_template,
        images_relative_path_prefix
):

    messages = []
    for test_data_sample in test_data:
        if system_prompt is not None:
            one_problem_message = [
                {
                    "role": "system", "content": system_prompt
                },
                {
                    "role": "user", "content": [
                        {"type": "text", "text": question_template.format(question=test_data_sample['problem'])},
                        {"image": "file://" + images_relative_path_prefix + test_data_sample['image']},
                    ]
                }
            ]
        else:
            one_problem_message = [
                {
                    "role": "user", "content": [
                        {"type": "text", "text": question_template.format(question=test_data_sample['problem'])},
                        {"image": "file://" + images_relative_path_prefix + test_data_sample['image']},
                    ]
                }
            ]
        messages.append(one_problem_message)

    texts_with_chat_template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    processed_images, processed_videos = process_vision_info(messages)
    
    model_inputs = processor(
        text=texts_with_chat_template,
        images=processed_images,
        videos=processed_videos,
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    input_output_token_ids = model.generate(**model_inputs, max_new_tokens=4096)

    output_token_ids = []
    for single_ex_input_token_ids, single_ex_input_output_token_ids in zip(model_inputs.input_ids, input_output_token_ids):
        output_token_ids.append(single_ex_input_output_token_ids[len(single_ex_input_token_ids):])

    output_texts = processor.batch_decode(output_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)

    return output_texts

def qwen_inference_with_tqdm(        
        model,
        processor,
        test_data,
        system_prompt,
        question_template,
        images_relative_path_prefix
):
    output_texts = []
    for test_data_sample in tqdm(test_data):
        output_text = qwen_inference(
            model,
            processor,
            [test_data_sample],
            system_prompt,
            question_template,
            images_relative_path_prefix,
        )[0]
        output_texts.append(output_text)
    
    return output_texts


def get_system_question_prompt(reasoning=True):
    if not reasoning:
        system_prompt = '''The final answer MUST BE enclosed within <answer> </answer> tags.
        You should respond in this format only <answer>your_final_answer</answer>.'''
        question_template = """{question}
        You should respond the user with the correct letter only A,B,C,D enclosed in `<answer> </answer>` tags."""

        return system_prompt, question_template
    
    if reasoning:
        system_prompt = """You FIRST think about the reasoning process as an internal monologue and then provide the final answer.
        The reasoning process MUST BE enclosed within <think> </think> tags.
        The final answer MUST BE enclosed within <answer> </answer> tags.
        for example <think>your_thinking_process</think><answer>your_final_answer</answer>."""
        question_template = "{question}. Think through the question step by step in <think>...</think> tags. Then provide the correct single-letter choice (A, B, C, D,...) inside <answer>...</answer> tags."

        return system_prompt, question_template


def extract_answers_from_tags(texts):
    """
    Extracts single-letter answers from a list of strings, 
    only if they are inside <answer>...</answer> tags.
    Returns None for items where no answer is found.
    
    Args:
        texts (list[str]): List of text outputs from the model.
    
    Returns:
        list[Optional[str]]: List of extracted answers or None.
    """
    results = []
    answer_pattern = r'<answer>\s*(.*?)\s*</answer>'
    # answer_pattern = r"<answer>\s*([A-Z])\s*</answer>"

    for txt in texts:
        match = re.search(answer_pattern, txt)
        if match:
            results.append(match.group(1))
        else:
            results.append(None)
    return results

def compute_accuracy(ground_truth, predictions):
    """
    Compute accuracy between ground truth and predictions.
    Ignores cases where prediction is None.
    """
    assert len(ground_truth) == len(predictions), "Lengths must match"
    
    correct = 0
    total = 0
    
    for gt, pred in zip(ground_truth, predictions):
        if pred is None:  # skip invalid predictions
            continue
        total += 1
        if str(gt).strip().upper() == str(pred).strip().upper():
            correct += 1
    
    return correct / total if total > 0 else 0.0


def run_exp(reasoning):    
    output_texts = qwen_inference_with_tqdm(
        model,
        processor,
        test_data_subset,
        *get_system_question_prompt(reasoning),
        images_relative_path_prefix,    
    )
    answers_output_texts = extract_answers_from_tags(output_texts) if reasoning else output_texts
    ground_truth_answers = extract_answers_from_tags([x['solution'] for x in test_data_subset])

    return compute_accuracy(ground_truth_answers, answers_output_texts)

if __name__ == "__main__":
    acc_reasoning = run_exp(reasoning=True)
    acc_no_reasoning = run_exp(reasoning=False)
    results = {
        "zero_shot_with_reasoning": acc_reasoning,
        "zero_shot_without_reasoning": acc_no_reasoning,
    }

    with open("zero_shot_results.json", "w") as f:
        json.dump(results, f, indent=4)
