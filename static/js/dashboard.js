let historyList = [];

function setMode(mode){

    fetch(`/set_mode/${mode}`)
    .then(res => res.json())
    .then(() => {

        document.querySelectorAll(".mode-btn")
        .forEach(btn => btn.classList.remove("active-mode"));

        if(mode === "huruf") document.querySelectorAll(".mode-btn")[0].classList.add("active-mode");
        if(mode === "angka") document.querySelectorAll(".mode-btn")[1].classList.add("active-mode");
        if(mode === "kata") document.querySelectorAll(".mode-btn")[2].classList.add("active-mode");

        document.getElementById("mode").innerHTML = mode.toUpperCase();
    });
}

function updateHistory(prediction){

    if(prediction === "-" || prediction === "Tidak Dikenali") return;

    const last = historyList[historyList.length - 1];
    if(last && last.label === prediction) return;

    historyList.push({
        label: prediction,
        time: new Date().toLocaleTimeString("id-ID")
    });

    if(historyList.length > 10) historyList.shift();

    let html = "";

    historyList.slice().reverse().forEach(item => {
        html += `
        <div class="timeline-item">
            <strong>${item.label}</strong>
            <small>${item.time}</small>
        </div>`;
    });

    document.getElementById("history").innerHTML = html;
}

function updateDashboard(){

    fetch("/stats")
    .then(res => res.json())
    .then(data => {

        const confidence = Number(data.confidence);

        document.getElementById("prediction").innerHTML = data.prediction;
        document.getElementById("hands").innerHTML = data.hands;
        document.getElementById("mode").innerHTML = data.mode;
        document.getElementById("confidenceText").innerHTML = `Confidence ${confidence}%`;

        const bar = document.getElementById("confidenceBar");
        bar.style.width = confidence + "%";
        bar.innerHTML = confidence + "%";

        updateHistory(data.prediction);

    })
    .catch(() => {
        document.getElementById("prediction").innerHTML = "OFFLINE";
    });
}

setInterval(updateDashboard, 400);
updateDashboard();