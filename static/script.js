
const imageInput = document.getElementById("imageInput");
const browseButton = document.getElementById("browseButton");
const changeButton = document.getElementById("changeButton");
const uploadArea = document.getElementById("uploadArea");
const previewContainer = document.getElementById("previewContainer");
const imagePreview = document.getElementById("imagePreview");
const fileName = document.getElementById("fileName");
const predictButton = document.getElementById("predictButton");
const statusMessage = document.getElementById("statusMessage");
const resultCard = document.getElementById("resultCard");

let selectedFile = null;

// Open file selection
browseButton.addEventListener("click", () => {
    imageInput.click();
});

changeButton.addEventListener("click", () => {
    imageInput.click();
});

// Handle selected image
imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        alert("Please select a JPG, JPEG or PNG image.");
        imageInput.value = "";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        alert("Image size must be less than 5 MB.");
        imageInput.value = "";
        return;
    }

    selectedFile = file;

    const imageURL = URL.createObjectURL(file);

    imagePreview.src = imageURL;
    fileName.textContent = file.name;

    uploadArea.hidden = true;
    previewContainer.hidden = false;

    predictButton.disabled = false;
    resultCard.hidden = true;
    statusMessage.textContent = "";
});


// Drag and drop support
uploadArea.addEventListener("dragover", (event) => {
    event.preventDefault();
    uploadArea.style.background = "#e6f5f2";
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.style.background = "#f8fcfb";
});

uploadArea.addEventListener("drop", (event) => {
    event.preventDefault();
    uploadArea.style.background = "#f8fcfb";

    const file = event.dataTransfer.files[0];

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type) ||
        file.size > 5 * 1024 * 1024) {
        alert("Please select a valid JPG or PNG image under 5 MB.");
        return;
    }

    // Transfer dropped file to the input
    const transfer = new DataTransfer();
    transfer.items.add(file);
    imageInput.files = transfer.files;

    imageInput.dispatchEvent(new Event("change"));
});


// Send image to Flask backend
predictButton.addEventListener("click", async () => {

    if (!selectedFile) {
        alert("Please select an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile);

    predictButton.disabled = true;
    statusMessage.textContent = "Analyzing image... Please wait.";
    resultCard.hidden = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        // Display prediction
        document.getElementById("predictedClass").textContent =
            data.prediction.toUpperCase();

        document.getElementById("confidence").textContent =
            data.confidence + "%";

        // Display all class scores
        const scoresContainer =
            document.getElementById("scoresContainer");

        scoresContainer.innerHTML = "";

        Object.entries(data.scores).forEach(([name, score]) => {

            const row = document.createElement("div");
            row.className = "score-row";

            row.innerHTML = `
                <div class="score-label">
                    <span>${name.toUpperCase()}</span>
                    <strong>${score}%</strong>
                </div>

                <div class="score-bar">
                    <div class="score-fill"
                         style="width: ${score}%"></div>
                </div>
            `;

            scoresContainer.appendChild(row);
        });

        resultCard.hidden = false;
        statusMessage.textContent = "Analysis completed successfully.";

    } catch (error) {

        statusMessage.textContent = error.message;

    } finally {

        predictButton.disabled = false;
    }
});
