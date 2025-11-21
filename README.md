# Strava Chat Agent - Deployment Guide

## 🏃‍♂️ Strava Data Analysis Chat Agent

A Streamlit app with LangChain integration for chatting with your Strava data.

## Local Development

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Get Your Strava Data**:
   ```bash
   python get_data.py
   ```

3. **Run the App**:
   ```bash
   streamlit run streamlit_app.py
   ```

4. **Add OpenAI API Key** in the sidebar to enable chat.

## DigitalOcean Deployment

### Prerequisites
- DigitalOcean account
- GitHub repository with your code
- OpenAI API key

### Deploy Steps

1. **Push to GitHub**: Make sure your code is in a GitHub repository

2. **Go to DigitalOcean Apps**: https://cloud.digitalocean.com/apps

3. **Create New App**:
   - Choose "GitHub" as source
   - Select your repository
   - Choose the main branch

4. **Configure Build**:
   - Build Command: `pip install -r requirements.txt`
   - Run Command: `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`

5. **Set Environment Variables**:
   - `OPENAI_API_KEY`: Your OpenAI API key
   - `PORT`: 8080

6. **Deploy** and wait for build completion

### Chat Examples

Ask questions like:
- "What's my average running pace?"
- "Show me my longest activities"
- "How many runs did I do this month?"
- "What's my total cycling distance?"

### Cost
- DigitalOcean: ~$5/month (basic tier)
- OpenAI API: Pay per use (~$0.01-0.10 per conversation)

### Troubleshooting

- **No data**: Run `python get_data.py` first
- **Chat not working**: Check OpenAI API key is set
- **Build fails**: Verify all dependencies in requirements.txt