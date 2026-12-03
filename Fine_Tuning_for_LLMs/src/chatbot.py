
# Step 1: Load the necessary libraries and models
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline, AutoModelForSeq2SeqLM
from flask import Flask, request, jsonify
import json

# Identify the Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Chatbot running in {DEVICE}')

if DEVICE.type == "cpu":
    T5_MODEL_NAME = "google/flan-t5-small"
    TEXT_GENERATION_MODEL_NAME = "gpt2"
    SUMMARY_NUM_BEAMS = 1
    CONVERSATION_SUMMARY_MAX_NEW_TOKENS = 128
    TEXT_SUMMARY_MAX_NEW_TOKENS = 128
    QA_MAX_NEW_TOKENS = 64
    TEXT_GENERATION_MAX_NEW_TOKENS = 64
else:
    T5_MODEL_NAME = "google/flan-t5-large"
    TEXT_GENERATION_MODEL_NAME = "gpt2-large"
    SUMMARY_NUM_BEAMS = 4
    CONVERSATION_SUMMARY_MAX_NEW_TOKENS = 500
    TEXT_SUMMARY_MAX_NEW_TOKENS = 150
    QA_MAX_NEW_TOKENS = 64
    TEXT_GENERATION_MAX_NEW_TOKENS = 64

# Load Sentiment Analysis Model
sentiment_model = AutoModelForSequenceClassification\
    .from_pretrained("distilbert/distilbert-base-uncased-finetuned-sst-2-english")\
    .to(DEVICE)\
    .eval()
sentiment_tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# Load Summarization Model
t5_model = AutoModelForSeq2SeqLM.from_pretrained(T5_MODEL_NAME).to(DEVICE).eval()

summarization_model = t5_model
summarization_tokenizer = AutoTokenizer.from_pretrained(T5_MODEL_NAME)

# Load Question Answering Model
qa_model = t5_model
qa_tokenizer = summarization_tokenizer

# Load Generic Decoder-Only Model
pipe = pipeline(
    "text-generation",
    model=TEXT_GENERATION_MODEL_NAME,
    device=0 if DEVICE.type == "cuda" else -1,
)

# Initialize Flask App
app = Flask(__name__)
conversation_history = []
conversation_summaries = []

def summarize_conversation(conversation):
    conversation_text = " ".join(conversation)
    inputs = summarization_tokenizer(
        f"Summarize: {conversation_text}",
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        summary_ids = summarization_model.generate(
            **inputs,
            max_new_tokens=CONVERSATION_SUMMARY_MAX_NEW_TOKENS,
            num_beams=SUMMARY_NUM_BEAMS,
        )

    summary = summarization_tokenizer.decode(summary_ids[0], skip_special_tokens=True,)
    return summary


# def summarize_conversation(conversation):
#     conversation_text = " ".join(conversation)
#     inputs = summarization_tokenizer(f'Summarize: {conversation_text}', return_tensors="pt", max_length=512, truncation=True, padding=True)
#     summary_ids = summarization_model.generate(inputs['input_ids'], max_length=500, num_beams=4, early_stopping=True)
#     summary = summarization_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
#     return summary

def summarize_text(text):
    inputs = summarization_tokenizer(
        f"Summarize: {text}",
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        summary_ids = summarization_model.generate(
            **inputs,
            max_new_tokens=TEXT_SUMMARY_MAX_NEW_TOKENS,
            num_beams=SUMMARY_NUM_BEAMS,
        )

    summary = summarization_tokenizer.decode(summary_ids[0], skip_special_tokens=True,)
    return summary

# def summarize_text(text):
#     inputs = summarization_tokenizer(f'Summarize: {text}', return_tensors="pt", max_length=512, truncation=True, padding=True)
#     summary_ids = summarization_model.generate(inputs['input_ids'], max_length=150, num_beams=4, early_stopping=True)
#     summary = summarization_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
#     return summary


def answer_question(question):
    inputs = qa_tokenizer(f'question: {question} answer: ', return_tensors="pt")
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        answer_ids = qa_model.generate(**inputs)

    answer = qa_tokenizer.decode(answer_ids[0], skip_special_tokens=True)
    return answer

# def answer_question(question):
#     inputs = qa_tokenizer(f'question: {question} answer: ', return_tensors="pt")
#     answer_ids = qa_model.generate(**inputs, max_new_tokens=QA_MAX_NEW_TOKENS)
#     answer = qa_tokenizer.decode(answer_ids[0], skip_special_tokens=True)
#     return answer

def generate_response(message):
    # context = " ".join(conversation_history)
    sentiment = analyze_sentiment(message)
    if sentiment == "negative":
        prompt = f"The user is angry. Their message: {message}"
    else:
        prompt = message
    response = pipe(prompt, max_new_tokens=TEXT_GENERATION_MAX_NEW_TOKENS)[0]["generated_text"]
    return response

def analyze_sentiment(text):
    inputs = sentiment_tokenizer(text, return_tensors="pt", truncation=True)
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = sentiment_model(**inputs)
        sentiment_scores = torch.softmax(outputs.logits, dim=-1)[0]

    label_id = sentiment_scores.argmax().item()
    sentiment = sentiment_model.config.id2label[label_id].lower()
    return sentiment


# def analyze_sentiment(text):
#     inputs = sentiment_tokenizer(text, return_tensors="pt", truncation=True)
#     outputs = sentiment_model(inputs)
#     sentiment_score = tf.nn.softmax(outputs.logits, axis=-1).numpy()
#     sentiment = "positive" if sentiment_score[0][1] > 0.5 else "negative"
#     return sentiment

@app.route('/reset', methods=['POST'])
def reset_conversation():
    global conversation_history
    global conversation_summaries
    summary = summarize_conversation(conversation_history)
    conversation_summaries.append(summary)
    conversation_history = []
    return jsonify({"message": "Conversation has been reset.", "summary": summary})

@app.route('/greet', methods=['GET'])
def greet_user():
    return jsonify({"message": "Hello! How can I assist you today?"})

@app.route('/chat', methods=['POST'])
def chat():
    print('entered chat')
    
    try:
        global conversation_history
        user_message = request.json.get('message')
        conversation_history.append(f'User: {user_message}')

        print('will determine task')
        # Determine the task based on the message
        if "summarize" in user_message.lower():
            print("summarize")
            response = summarize_text(user_message)
        elif "?" in user_message:
            print("question")
            response = answer_question(user_message)
        else:
            print("default")
            response = generate_response(user_message)

        sentiment = analyze_sentiment(user_message)
        conversation_history.append(f'Agent: {response}')
    except Exception as exc:
        app.logger.exception("Error handling /chat request")
        return jsonify({"error": str(exc)}), 500
    
    return jsonify({"response": response})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
