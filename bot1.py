from flask import Flask, request, jsonify, render_template_string, redirect, url_for, session
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import random

app = Flask(__name__)
app.secret_key = "reethika_secret_key"  # session security key

# LOAD & TRAIN MODEL USING DATASETS
train_df = pd.read_excel("data/train.xlsx", header=None)
val_df = pd.read_excel("data/val_1.xlsx", header=None)

train_df[['text', 'label']] = train_df[0].str.split(";", expand=True)
val_df[['text', 'label']] = val_df[0].str.split(";", expand=True)

# ML model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(train_df["text"], train_df["label"])

# Emotion replies
emotion_responses = {
    "joy": ["Keep smiling! Your joy is contagious 😄", "That's wonderful, stay happy! 🌈"],
    "sadness": ["I'm here with you 💛, take a deep breath.", "It’s okay to feel sad sometimes, let it out gently."],
    "anger": ["Take a deep breath 😌, let’s relax a bit.", "Try to calm down, I’m here to help."],
    "fear": ["Everything will be okay 🕊️, breathe slowly.", "Don’t worry, we can handle it together."],
    "disgust": ["Hmm, that doesn’t feel good. Let’s focus on something nice.", "Try to shift your attention to something positive!"],
    "surprise": ["Wow! That caught you off guard 😲", "Interesting! That’s a surprise indeed."],
    "neutral": ["I’m listening 🤗, tell me more.", "Let’s chat, I’m here for you."]
}

# ------------------ LOGIN HTML ------------------
LOGIN_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Login</title>
    <style>
    body {
        background:#121212;
        font-family: Segoe UI;
        display:flex;
        justify-content:center;
        align-items:center;
        height:100vh;
        color:white;
    }
    .box {
        background:#1e1e1e;
        padding:30px;
        border-radius:16px;
        width:350px;
        text-align:center;
        box-shadow:0 4px 25px rgba(0,0,0,0.5);
    }
    input {
        width:90%; padding:12px; margin:10px 0;
        border:none; outline:none;
        border-radius:10px; background:#2c2c2c; color:white;
    }
    button {
        padding:12px 20px; background:#333; border:none; color:white;
        border-radius:10px; cursor:pointer; font-weight:bold;
    }
    </style>
</head>
<body>
<div class="box">
    <h2>🔐 Login to Emotion Bot</h2>
    <form method="POST" action="/login">
        <input type="text" name="username" placeholder="Enter username" required><br>
        <input type="password" name="password" placeholder="Enter password" required><br>
        <button type="submit">Login</button>
    </form>
</div>
</body>
</html>
"""

# ------------------ CHATBOT HTML ------------------
CHAT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial"
<title>Emotion Chatbot</title>
<style>
body {
    background:#121212;
    font-family:Segoe UI;
    display:flex; justify-content:center; align-items:center;
    height:100vh; margin:0;
}
.chat-container {
    width:400px; max-width:90%; background:#1e1e1e; border-radius:16px;
    box-shadow:0 4px 25px rgba(0,0,0,0.5);
    display:flex; flex-direction:column; overflow:hidden;
}
header {
    background:#2c2c2c; padding:16px; font-size:18px; font-weight:bold;
    color:#f0f0f0; text-align:center; position:relative;
}
.logout { 
    position:absolute; right:15px; top:15px; color:#ff6666; 
    cursor:pointer; font-size:14px; text-decoration:none;
}
.chat-box { flex:1; padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
.user-msg, .bot-msg { max-width:75%; padding:12px 16px; border-radius:20px; }
.user-msg { background:#333; color:#fff; align-self:flex-end; border-bottom-right-radius:0; }
.bot-msg { background:#2c2c2c; color:#fff; align-self:flex-start; border-bottom-left-radius:0; }
.input-container { display:flex; border-top:1px solid #444; background:#1e1e1e;}
input { flex:1; background:#121212; border:none; padding:12px; color:white; }
button { background:#333; border:none; padding:12px; color:white; font-weight:bold; cursor:pointer; }
</style>
</head>
<body>
<div class="chat-container">
<header>
🤖 My Emotion Bot
<a href="/logout" class="logout">Logout</a>
</header>
<div id="chat-box" class="chat-box"></div>
<div class="input-container">
<input type="text" id="user-input" placeholder="Type your message...">
<button id="send-btn">Send</button>
</div>
</div>
<script>
const sendBtn=document.getElementById("send-btn");
const userInput=document.getElementById("user-input");
const chatBox=document.getElementById("chat-box");
sendBtn.addEventListener("click",()=>sendMessage());
userInput.addEventListener("keypress",(e)=>{ if(e.key==="Enter") sendMessage();});
async function sendMessage(){
    const text=userInput.value.trim(); if(!text) return;
    append(text,"user"); userInput.value="";
    const res=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text})});
    const data=await res.json(); append("[" + data.emotion + "] " + data.bot_reply,"bot");
}
function append(msg,sender){
    const div=document.createElement("div");
    div.className=sender==="user"?"user-msg":"bot-msg";
    div.textContent=msg; chatBox.appendChild(div); chatBox.scrollTop=chatBox.scrollHeight;
}
</script>
</body>
</html>
"""

# ---------------- ROUTES ----------------
@app.route("/", methods=["GET"])
def home():
    if "user" in session:
        return render_template_string(CHAT_TEMPLATE)
    return redirect("/login")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "1234":
            session["user"] = request.form["username"]
            return redirect("/")
        else:
            return "<h2 style='color:red'>Invalid credentials</h2>" + LOGIN_TEMPLATE
    return render_template_string(LOGIN_TEMPLATE)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    text = data.get("text", "")
    emotion = model.predict([text])[0]
    bot_reply = random.choice(emotion_responses.get(emotion, ["I hear you 🤗"]))
    return jsonify({"emotion": emotion, "bot_reply": bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
