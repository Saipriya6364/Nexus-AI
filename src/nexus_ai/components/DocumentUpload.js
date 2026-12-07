
async function handleUpload() {

    const fileInput = document.getElementById("fileInput");
    const message = document.getElementById("message");

    const file = fileInput.files[0];

    if (!file) {
        message.textContent = "Please select a file first.";
        return;
    }

    try {
        message.textContent = "Requesting upload URL...";

        // 1. Request presigned URL from FastAPI
        const response = await fetch(
            "http://127.0.0.1:8000/api/documents/uploads",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    filename: file.name
                })
            }
        );

        if (!response.ok) {
            throw new Error("Failed to generate upload URL");
        }

        const data = await response.json();

        // 2. Upload actual file to S3
        message.textContent = "Uploading file to S3...";

        const uploadResponse = await fetch(data.upload_url, {
            method: "PUT",
            headers: data.headers,
            body: file
        });

        if (!uploadResponse.ok) {
            throw new Error("S3 upload failed");
        }

        message.textContent = "File uploaded successfully!";

    } catch (error) {

        message.textContent = error.message;
        console.error(error);

    }
}
