# 🚀 Quick Start: Deploy in 5 Minutes

Choose your deployment method and get Chronos-2 running in minutes.

## Option 1: Gradio (Fastest - Free GPU)

### Step 1: Test Locally
```bash
cd deployments/gradio
pip install -r requirements.txt
python app.py
```
Visit: http://localhost:7860

### Step 2: Deploy to Hugging Face (Free!)
1. Create account: https://huggingface.co/join
2. Create new Space: https://huggingface.co/spaces
3. Choose: Gradio SDK
4. Upload files: `app.py`, `requirements.txt`, `README.md`
5. Done! Your app is live with a public URL

**Time:** 3 minutes | **Cost:** Free | **GPU:** Available

---

## Option 2: Streamlit (Free Hosting)

### Step 1: Test Locally
```bash
cd deployments/streamlit
pip install -r requirements.txt
streamlit run app.py
```
Visit: http://localhost:8501

### Step 2: Deploy to Streamlit Cloud (Free!)
1. Push code to GitHub
2. Go to: https://share.streamlit.io
3. Click "New app"
4. Select your repo and `deployments/streamlit/app.py`
5. Click "Deploy"

**Time:** 3 minutes | **Cost:** Free | **GPU:** Not available (CPU only)

---

## Option 3: FastAPI (Production Ready)

### Step 1: Test Locally
```bash
cd deployments/fastapi
pip install -r requirements.txt
python main.py
```
Visit:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs

### Step 2: Deploy with Docker
```bash
cd deployments/fastapi
docker-compose up -d
```

### Step 3: Deploy to Railway (Easy)
1. Install Railway CLI:
   ```bash
   npm install -g @railway/cli
   ```

2. Login and deploy:
   ```bash
   railway login
   cd deployments/fastapi
   railway init
   railway up
   ```

3. Get your public URL:
   ```bash
   railway domain
   ```

**Time:** 5 minutes | **Cost:** $5/month | **GPU:** Optional

---

## Test Your Deployment

### Test Gradio
```bash
# Upload test CSV or use sample data
# Try different parameters
# Download forecast results
```

### Test FastAPI
```bash
# Health check
curl http://localhost:8000/health

# Forecast request
curl -X POST "http://localhost:8000/forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "dates": ["2020-01", "2020-02", "2020-03"],
      "values": [100, 105, 103]
    },
    "context_length": 3,
    "prediction_length": 2
  }'
```

### Test Streamlit
```bash
# Open browser
# Upload CSV file
# Adjust parameters in sidebar
# Click "Generate Forecast"
# Download results
```

---

## What You Get

### Gradio Deployment
✅ Web interface at https://huggingface.co/spaces/USERNAME/SPACE_NAME
✅ Auto-generated API
✅ GPU acceleration (paid upgrade)
✅ Share button for public access

### Streamlit Deployment
✅ Dashboard at https://USERNAME-APP_NAME.streamlit.app
✅ Custom domain support
✅ Auto-deploy on git push
✅ Built-in analytics

### FastAPI Deployment
✅ REST API at https://YOUR_APP.railway.app
✅ OpenAPI docs at /docs
✅ Health check at /health
✅ Scalable infrastructure

---

## Next Steps

### Customize Your Deployment

**Change Branding:**
- Edit app titles and descriptions
- Add your logo
- Customize colors/themes

**Add Features:**
- Multiple models comparison
- Historical backtesting
- Email alerts for forecasts
- Database integration

**Optimize Performance:**
- Enable GPU (Gradio/Modal)
- Add caching
- Implement rate limiting
- Set up monitoring

### Production Checklist

- [ ] Add authentication
- [ ] Enable HTTPS
- [ ] Set up monitoring
- [ ] Configure backups
- [ ] Add rate limiting
- [ ] Set up logging
- [ ] Test error handling
- [ ] Document API usage
- [ ] Create user guide
- [ ] Set up CI/CD

---

## Troubleshooting

### Common Issues

**Model won't load:**
```bash
# Check internet connection
ping autogluon.s3.amazonaws.com

# Check disk space (need ~2GB)
df -h

# Verify Chronos installation
python -c "from chronos import BaseChronosPipeline; print('OK')"
```

**Out of memory:**
- Reduce context_length
- Use smaller model variant
- Increase container memory
- Enable pagination

**Slow performance:**
- Upgrade to GPU
- Reduce quantile_levels
- Cache results
- Use async processing

---

## Cost Estimation

### Free Options
- **Gradio on HF Spaces:** $0 (CPU) / $0.60/hr (T4 GPU)
- **Streamlit Cloud:** $0 (CPU only)
- **Railway:** $5/month free credit

### Paid Options
- **Modal:** $0.60/hr (T4), $3.15/hr (A10G)
- **Replicate:** $0.23/hr (T4)
- **AWS SageMaker:** Starting at $0.736/hr

### Cost Optimization
1. Use free CPU tier for low traffic
2. Auto-scale GPU instances
3. Cache frequent requests
4. Set usage limits
5. Monitor costs daily

---

## Support & Resources

**Documentation:**
- Gradio: `deployments/gradio/README.md`
- FastAPI: `deployments/fastapi/README.md`
- Streamlit: `deployments/streamlit/README.md`

**Community:**
- Chronos GitHub: https://github.com/amazon-science/chronos-forecasting
- Hugging Face Forums: https://discuss.huggingface.co
- Streamlit Forum: https://discuss.streamlit.io

**Examples:**
- Sample datasets included in each deployment
- API examples in FastAPI docs
- Jupyter notebooks in `/forecasts` directory

---

**Ready to deploy? Pick your option above and follow the steps!**
