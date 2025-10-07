from qwen_vl_utils import process_vision_info
from tqdm import tqdm


# def qwen_inference(
#         model,
#         processor,
#         test_data,
#         system_prompt,
#         question_template,
#         images_relative_path_prefix
# ):

#     messages = []
#     for test_data_sample in test_data:
#         if system_prompt is not None:
#             one_problem_message = [
#                 {
#                     "role": "system", "content": system_prompt
#                 },
#                 {
#                     "role": "user", "content": [
#                         {"type": "text", "text": question_template.format(question=test_data_sample['problem'])},
#                         {"image": "file://" + images_relative_path_prefix + test_data_sample['image']},
#                     ]
#                 }
#             ]
#         else:
#             one_problem_message = [
#                 {
#                     "role": "user", "content": [
#                         {"type": "text", "text": question_template.format(question=test_data_sample['problem'])},
#                         {"image": "file://" + images_relative_path_prefix + test_data_sample['image']},
#                     ]
#                 }
#             ]
#         messages.append(one_problem_message)

#     texts_with_chat_template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     processed_images, processed_videos = process_vision_info(messages)
    
#     model_inputs = processor(
#         text=texts_with_chat_template,
#         images=processed_images,
#         videos=processed_videos,
#         padding=True,
#         return_tensors="pt"
#     ).to(model.device)

#     input_output_token_ids = model.generate(**model_inputs, max_new_tokens=4096)

#     output_token_ids = []
#     for single_ex_input_token_ids, single_ex_input_output_token_ids in zip(model_inputs.input_ids, input_output_token_ids):
#         output_token_ids.append(single_ex_input_output_token_ids[len(single_ex_input_token_ids):])

#     output_texts = processor.batch_decode(output_token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)

#     return output_texts

def make_prompt(system_prompt, question_template, images_relative_path_prefix, data_sample):
    full_prompt = [
        {
            "role": "system", "content": system_prompt
        },
        {
            "role": "user", "content": [
                {"type": "text", "text": question_template.format(question=data_sample['problem'])},
                {"image": "file://" + images_relative_path_prefix + data_sample['image']},
            ]
        }
    ]
    return full_prompt

def qwen_inference(
        model,
        processor,
        data,
        system_prompt,
        question_template,
        images_relative_path_prefix
):

    messages = []
    for data_sample in data:
        one_problem_message = make_prompt(system_prompt, question_template, images_relative_path_prefix, data_sample)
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
        data,
        system_prompt,
        question_template,
        images_relative_path_prefix
):
    output_texts = []
    for data_sample in tqdm(data):
        output_text = qwen_inference(
            model,
            processor,
            [data_sample],
            system_prompt,
            question_template,
            images_relative_path_prefix,
        )[0]
        output_texts.append(output_text)
    
    return output_texts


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