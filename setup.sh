# Create and activate the virtual environment
conda create -n fusion python=3.11 -y
conda activate fusion

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -m pip list

# Create the local environment file for API keys
touch .env
echo "GROQ_API_KEY=your_key_here"   >> .env
echo "COHERE_API_KEY=your_key_here" >> .env
