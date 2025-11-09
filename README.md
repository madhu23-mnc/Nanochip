# 🫀 DTwin Pro: Advanced Digital Health Platform

An advanced, interactive Streamlit-based cardiovascular health monitoring and risk assessment platform with AI-powered insights.

## ✨ Key Features

### 🆕 New Innovations (Compared to Base Version)

1. **Multi-Tab Navigation Dashboard**
   - Organized interface with 5 dedicated tabs: Dashboard, Analytics, Trends, Profile, Settings
   - Enhanced user experience with intuitive navigation

2. **Historical Data Tracking**
   - SQLite database for persistent storage of assessments
   - Trend analysis over time
   - Export functionality for health records

3. **Advanced Health Analytics**
   - Risk factor breakdown visualization
   - Comparison with population norms
   - Interactive charts and graphs
   - Health score calculation system

4. **Enhanced Visualizations**
   - Real-time heart rate monitoring with reference zones
   - Risk factor impact charts
   - Trend analysis graphs
   - Interactive Plotly visualizations

5. **Comprehensive Health Score System**
   - 0-100 health score with grades (Excellent, Good, Fair, Needs Attention)
   - Multi-factor scoring including heart rate and HRV

6. **User Profile Management**
   - Personal information storage
   - Health statistics dashboard
   - Customizable settings

7. **Export & Reporting**
   - CSV export for assessment history
   - Automated health reports generation
   - Data portability

8. **Enhanced AI Recommendations**
   - More detailed factor analysis
   - Structured recommendations with actionable steps
   - Warning signs monitoring

9. **Improved Risk Assessment**
   - 5-tier risk categorization (Critical, High, Moderate, Low-Moderate, Low)
   - Individual factor risk analysis
   - Color-coded visual indicators

10. **Better Real-time Monitoring**
    - Extended data buffer (200 points vs 100)
    - Additional metrics (Range, HRV)
    - Enhanced visualizations with reference zones

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Required Files**
   - `cardio.joblib` - ML model file (should be in project directory)
   - `med.env` - Environment file with API keys

3. **Run the Application**
   ```bash
   streamlit run heart_advanced.py
   ```

   The app will automatically open in your default web browser at `http://localhost:8501`

## 📋 Usage Guide

### Dashboard Tab
- **Start/Stop Monitoring**: Click to begin real-time heart rate tracking
- **Enter Health Metrics**: Fill in your health information
- **Assess Risk**: Get instant cardiovascular risk assessment
- **View Health Score**: See your comprehensive health score
- **Get AI Recommendations**: Receive personalized health guidance

### Analytics Tab
- View detailed risk factor breakdown
- Compare your metrics with population norms
- Analyze individual risk factor impact

### Trends & History Tab
- View historical assessment data
- Track risk score trends over time
- Export data to CSV
- Generate health reports

### Profile Tab
- Manage personal information
- View health statistics
- Track assessment history

### Settings Tab
- Configure application preferences
- Manage data and history

## 🔧 Configuration

### Environment Variables (med.env)
```
OPENROUTER_KEY=your_openrouter_api_key
```

The app uses OpenRouter API for AI-powered health recommendations. Make sure your API key is set in the `med.env` file.

## 📊 Database

The application automatically creates a SQLite database (`heart_health.db`) to store:
- Assessment history
- Heart rate monitoring sessions
- User data

## 🎨 Features Breakdown

### Risk Assessment
- **5 Risk Categories**: Critical, High, Moderate, Low-Moderate, Low
- **Individual Factor Analysis**: Each health metric is evaluated separately
- **Visual Indicators**: Color-coded risk displays with icons

### Health Score System
- **Base Score**: 100 - risk percentage
- **Heart Rate Bonus**: +10 for optimal (60-100 BPM), +5 for acceptable range
- **HRV Bonus**: +5 for optimal heart rate variability (20-50 ms)
- **Final Grade**: Excellent (80+), Good (65+), Fair (50+), Needs Attention (<50)

### Real-time Monitoring
- **Extended Buffer**: 200 data points (vs 100 in base version)
- **Multiple Metrics**: Current, Average, HRV, Range
- **Reference Zones**: Visual normal range indicators
- **Session Tracking**: Unique session IDs for each monitoring session

## 🔄 Differences from Base Version

| Feature | Base Version | Advanced Version |
|---------|-------------|------------------|
| Navigation | Single page | Multi-tab navigation |
| Data Storage | Session only | SQLite database |
| History Tracking | No | Yes, with trends |
| Health Score | No | Comprehensive scoring |
| Visualizations | Basic charts | Advanced interactive charts |
| Export | No | CSV & Report export |
| User Profiles | No | Full profile management |
| Risk Categories | 3 levels | 5 levels |
| Factor Analysis | Basic | Detailed breakdown |
| Analytics | Limited | Comprehensive dashboard |

## 📱 Device Compatibility

The Streamlit app is fully responsive and accessible on:
- Desktop computers
- Tablets
- Mobile phones
- Any device with a web browser

## 🛠️ Troubleshooting

### Model File Not Found
Ensure `cardio.joblib` is in the same directory as `heart_advanced.py`

### API Errors
- Check your `med.env` file has the correct `OPENROUTER_KEY`
- Verify internet connection for AI recommendations

### Database Issues
- The app will auto-create the database on first run
- If issues occur, delete `heart_health.db` to reset

## 📝 License

This project is for educational and health monitoring purposes.

## 🤝 Contributing

Feel free to enhance and customize this application for your needs!

---

**Note**: This application is for informational purposes only and should not replace professional medical advice. Always consult with healthcare professionals for medical decisions.

