const API_URL = 'http://localhost:8080';

const dropZone = document.getElementById('drop-zone');
const imageInput = document.getElementById('image-input');
const imagePreview = document.getElementById('image-preview');
const dropText = document.getElementById('drop-text');
const form = document.getElementById('upload-form');
const queryInput = document.getElementById('query-input');
const submitBtn = document.getElementById('submit-btn');
const btnText = submitBtn.querySelector('.btn-text');
const btnLoader = document.getElementById('btn-loader');
const statusMessage = document.getElementById('status-message');

const resultsPanel = document.getElementById('results-panel');
const resultImage = document.getElementById('result-image');
const procTimeEl = document.getElementById('proc-time');
const numDetectionsEl = document.getElementById('num-detections');
const instancesList = document.getElementById('instances-list');

let selectedFile = null;

// File Upload Handlers
dropZone.addEventListener('click', () => imageInput.click());

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length) {
    handleFile(e.dataTransfer.files[0]);
  }
});

imageInput.addEventListener('change', (e) => {
  if (e.target.files.length) {
    handleFile(e.target.files[0]);
  }
});

queryInput.addEventListener('input', validateForm);

function handleFile(file) {
  if (!file.type.startsWith('image/')) {
    alert('Please upload an image file (JPEG/PNG/WEBP)');
    return;
  }
  selectedFile = file;
  
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    imagePreview.classList.remove('hidden');
    dropText.classList.add('hidden');
  };
  reader.readAsDataURL(file);
  validateForm();
}

function validateForm() {
  submitBtn.disabled = !(selectedFile && queryInput.value.trim() !== '');
}

// Form Submission
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  // UI Loading State
  btnText.textContent = 'Processing...';
  btnLoader.classList.remove('hidden');
  submitBtn.disabled = true;
  resultsPanel.classList.add('hidden');
  statusMessage.textContent = 'Models are analyzing the image... This might take a minute depending on your hardware.';

  const formData = new FormData();
  formData.append('image', selectedFile);
  formData.append('query', queryInput.value.trim());
  
  const negativeQueryInput = document.getElementById('negative-query-input');
  if (negativeQueryInput && negativeQueryInput.value.trim() !== '') {
    formData.append('negative_query', negativeQueryInput.value.trim());
  }

  try {
    const response = await fetch(`${API_URL}/segment`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `Server error: ${response.status}`);
    }

    const data = await response.json();
    displayResults(data);
    statusMessage.textContent = 'Processing complete!';
  } catch (error) {
    console.error('Error:', error);
    statusMessage.textContent = `Error: ${error.message}`;
    alert(`Failed to process image:\n${error.message}\n\nMake sure the FastAPI backend is running on port 8080!`);
  } finally {
    // Reset UI State
    btnText.textContent = 'Segment Image';
    btnLoader.classList.add('hidden');
    validateForm();
  }
});

function displayResults(data) {
  // Show image
  resultImage.src = `data:image/jpeg;base64,${data.annotated_image_b64}`;
  
  // Show stats
  procTimeEl.textContent = `${data.processing_time_ms} ms`;
  numDetectionsEl.textContent = data.num_detections;
  
  // Build instances list
  instancesList.innerHTML = '';
  if (data.instances.length === 0) {
    instancesList.innerHTML = '<li class="instance-item">No instances found matching your query.</li>';
  } else {
    data.instances.forEach((inst, index) => {
      const li = document.createElement('li');
      li.className = 'instance-item';
      li.innerHTML = `
        <strong>Instance ${index + 1}: ${inst.label}</strong>
        <div class="instance-scores">
          <span>CLIP: ${inst.clip_score.toFixed(2)}</span>
          <span>SAM3: ${inst.sam_score.toFixed(2)}</span>
        </div>
      `;
      instancesList.appendChild(li);
    });
  }
  
  // Reveal panel
  resultsPanel.classList.remove('hidden');
  resultsPanel.scrollIntoView({ behavior: 'smooth' });
}
