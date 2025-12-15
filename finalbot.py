from flask import Flask, request, jsonify, render_template_string, redirect, session
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import random

app = Flask(__name__)
app.secret_key = "supersecretkey"

# TEMP USER DATABASE
users = {}

# ------------------- LOAD & TRAIN MODEL -------------------
train_df = pd.read_excel("data/train.xlsx", header=None)
val_df = pd.read_excel("data/val_1.xlsx", header=None)

train_df[['text', 'label']] = train_df[0].str.split(";", expand=True)
val_df[['text', 'label']] = val_df[0].str.split(";", expand=True)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(train_df["text"], train_df["label"])

emotion_responses = {
    "joy": ["Keep smiling! 😄", "That's wonderful, stay happy! 🌈"],
    "sadness": ["I'm here 💛, take a deep breath.", "It’s okay to feel sad sometimes."],
    "anger": ["Take a deep breath 😌", "Try to calm down, I’m here to help."],
    "fear": ["Everything will be okay 🕊️", "Don’t worry, we can handle it."],
    "disgust": ["That doesn't feel good, I understand.", "Let’s shift to something positive ❤️"],
    "surprise": ["Wow! 😲", "That’s unexpected!"],
    "neutral": ["I'm listening 🤗", "Tell me more…"]
}

# ------------------- TEMPLATES -------------------

START_PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>Get Started</title>
<style>
body { background:#121212;color:white;font-family:Segoe UI; display:flex;justify-content:center;align-items:center;height:100vh; }
.box { text-align:center; }
button { margin:10px;padding:12px 30px;background:#333;color:white;border:none;border-radius:8px;font-size:18px;cursor:pointer; }
button:hover { background:#555; }
</style>
</head>
<body>
<div class="box">
<h1>Welcome to Emotion Bot 🤖</h1>
<button onclick="window.location.href='/login'">Login</button>
<button onclick="window.location.href='/signup'">Signup</button>
</div>
</body>
</html>
"""

SIGNUP_PAGE = """
<!DOCTYPE html>
<html>
<head><title>Signup</title></head>
<style>
body { background:#121212;color:white;font-family:Segoe UI;display:flex;justify-content:center;align-items:center;height:100vh; }
form { background:#1e1e1e;padding:25px;border-radius:12px;width:300px; }
input { width:100%;padding:10px;margin:10px 0;border:none;border-radius:6px;background:#333;color:white; }
button { width:100%;padding:12px;background:#3b82f6;border:none;border-radius:6px;color:white;font-size:18px;cursor:pointer; }
p { text-align:center;margin-top:10px; }
</style>
<body>
<form method="POST">
<h2>Signup</h2>
<input name="username" placeholder="Enter Username" required>
<input name="password" placeholder="Enter Password" type="password" required>
<button type="submit">Create Account</button>
<p>Already have an account? <a href="/login" style="color:#3b82f6">Login</a></p>
</form>
</body>
</html>
"""

LOGIN_PAGE = """
<!DOCTYPE html>
<html>
<head><title>Login</title></head>
<style>
body { background:#121212;color:white;font-family:Segoe UI;display:flex;justify-content:center;align-items:center;height:100vh; }
form { background:#1e1e1e;padding:25px;border-radius:12px;width:300px; }
input { width:100%;padding:10px;margin:10px 0;border:none;border-radius:6px;background:#333;color:white; }
button { width:100%;padding:12px;background:#10b981;border:none;border-radius:6px;color:white;font-size:18px;cursor:pointer; }
p { text-align:center;margin-top:10px; }
</style>
<body>
<form method="POST">
<h2>Login</h2>
<input name="username" placeholder="Username" required>
<input name="password" placeholder="Password" type="password" required>
<button type="submit">Login</button>
<p>No account? <a href="/signup" style="color:#10b981">Signup</a></p>
</form>
</body>
</html>
"""

# ------------------- CHAT PAGE TEMPLATE -------------------
CHAT_PAGE = """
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

HTML_TEMPLATE = CHAT_PAGE

# ------------------- ROUTES -------------------

@app.route("/")
def start():
    return render_template_string(START_PAGE)

@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method == "POST":
        users[request.form["username"]] = request.form["password"]
        return redirect("/login")
    return render_template_string(SIGNUP_PAGE)

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        if request.form["username"] in users and users[request.form["username"]] == request.form["password"]:
            session["user"] = request.form["username"]
            return redirect("/chat")
    return render_template_string(LOGIN_PAGE)

@app.route("/chat")
def home():
    if "user" not in session:
        return redirect("/login")
    return render_template_string(HTML_TEMPLATE)

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect("/")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    text = data.get("text","")
    emotion = model.predict([text])[0]
    bot_reply = random.choice(emotion_responses.get(emotion,["I hear you 🤗"]))
    return jsonify({"emotion":emotion,"bot_reply":bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
