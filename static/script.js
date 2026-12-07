async function convertToText() {
    let file = document.getElementById("audio-file").files[0];
    if (!file) {
        alert("Please upload an audio file.");
        return;
    }

    let formData = new FormData();
    formData.append("audio", file);

    let response = await fetch("/speech-to-text", {
        method: "POST",
        body: formData,
    });

    let data = await response.json();
    document.getElementById("stt-result").innerText = data.text || `Error: ${data.error}`;
}

async function convertToSpeech() {
    let text = document.getElementById("text-input").value;
    if (!text) {
        alert("Please enter text.");
        return;
    }

    let response = await fetch("/text-to-speech", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text }),
    });

    let data = await response.json();
    if (data.message) alert(data.message);
}

async function startRealTimeRecognition() {
    alert("Starting Real-Time Sign Language Recognition...");
    let response = await fetch("/sign-language-live");
    if (response.ok) {
        console.log("Real-Time Recognition Started!");
    } else {
        let data = await response.json();
        alert(`Error: ${data.error}`);
    }
}
