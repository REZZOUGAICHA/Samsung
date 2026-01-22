from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load the regression model at startup
with open('price_regressor.pkl', 'rb') as f:
    model_package = pickle.load(f)

model = model_package['model']
feature_columns = model_package['feature_columns']
le_category = model_package['label_encoders']['category']
le_commodity = model_package['label_encoders']['commodity']

# Load historical data (needed for features)
df_reg = pd.read_csv('sample_data/wfp_food_prices_dza.csv', skiprows=[1])
df_reg['date'] = pd.to_datetime(df_reg['date'], dayfirst=True, errors='coerce')
df_reg['price'] = pd.to_numeric(df_reg['price'], errors='coerce')

# Calculate price_per_kg (same logic as training)
unit_conversion = {
    'KG': 1.0, '1 KG': 1.0, '500 G': 0.5, '250 G': 0.25, '100 G': 0.1,
    'Unit': 0.2, '30 pcs': 1.5, '12 pcs': 0.6,
    'L': 1.0, '1 L': 1.0, '500 ML': 0.5,
}
df_reg['unit_kg_factor'] = df_reg['unit'].map(unit_conversion)
df_reg = df_reg.dropna(subset=['unit_kg_factor', 'price'])
df_reg['price_per_kg'] = df_reg['price'] / df_reg['unit_kg_factor']

# Helper function to calculate distance
def haversine_distance(lat, lon, lat2=36.7538, lon2=3.0588):
    R = 6371
    lat, lon, lat2, lon2 = map(np.radians, [lat, lon, lat2, lon2])
    dlat = lat2 - lat
    dlon = lon2 - lon
    a = np.sin(dlat/2)**2 + np.cos(lat) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


@app.route('/predict', methods=['POST'])
def predict_price():
    """
    Predict price for a commodity
    
    Expected JSON input:
    {
        "commodity": "Tomatoes",
        "category": "vegetables and fruits",
        "date": "2024-01-15",  # Optional, defaults to today
        "latitude": 36.75,
        "longitude": 3.04
    }
    """
    try:
        data = request.get_json()
        
        # Extract inputs
        commodity = data.get('commodity')
        category = data.get('category')
        date_str = data.get('date', datetime.now().strftime('%Y-%m-%d'))
        latitude = float(data.get('latitude', 36.75))
        longitude = float(data.get('longitude', 3.04))
        
        # Validate required fields
        if not commodity or not category:
            return jsonify({
                'error': 'Missing required fields: commodity and category'
            }), 400
        
        # Parse date
        date = pd.to_datetime(date_str)
        
        # Get historical data for this commodity (all data BEFORE the prediction date)
        commodity_hist = df_reg[
            (df_reg['commodity'] == commodity) & 
            (df_reg['date'] < date)
        ].sort_values('date')
        
        # If commodity not found, use category history
        if len(commodity_hist) == 0:
            category_hist = df_reg[
                (df_reg['category'] == category) & 
                (df_reg['date'] < date)
            ]
            
            if len(category_hist) > 0:
                hist_data = category_hist['price_per_kg']
                data_source = f"category '{category}' (commodity not found in history)"
            else:
                # Use all historical data as fallback
                hist_data = df_reg[df_reg['date'] < date]['price_per_kg']
                data_source = "global average (commodity and category not found)"
        else:
            hist_data = commodity_hist['price_per_kg']
            data_source = f"commodity '{commodity}' history"
        
        # Calculate historical features
        if len(hist_data) > 0:
            reg_hist_mean = hist_data.mean()
            reg_hist_std = hist_data.std() if len(hist_data) > 1 else hist_data.mean() * 0.2
            reg_hist_min = hist_data.min()
            reg_hist_max = hist_data.max()
            reg_hist_median = hist_data.median()
            
            reg_price_lag1 = hist_data.iloc[-1] if len(hist_data) >= 1 else reg_hist_mean
            reg_price_lag2 = hist_data.iloc[-2] if len(hist_data) >= 2 else reg_hist_mean
            reg_price_lag3 = hist_data.iloc[-3] if len(hist_data) >= 3 else reg_hist_mean
            
            reg_price_change_3 = (reg_price_lag1 - hist_data.iloc[-4]) if len(hist_data) >= 4 else 0
            reg_price_change_7 = (reg_price_lag1 - hist_data.iloc[-8]) if len(hist_data) >= 8 else 0
            
            reg_rolling_mean_7 = hist_data.tail(7).mean()
            reg_rolling_mean_30 = hist_data.tail(30).mean()
            
            days_since_first = (date - commodity_hist['date'].min()).days if len(commodity_hist) > 0 else 0
        else:
            return jsonify({
                'error': 'No historical data available before the prediction date'
            }), 400
        
        # Build feature dictionary
        features = {}
        
        # Temporal features
        features['year'] = date.year
        features['month'] = date.month
        features['quarter'] = (date.month - 1) // 3 + 1
        features['day_of_week'] = date.dayofweek
        features['is_weekend'] = 1 if date.dayofweek >= 5 else 0
        
        # Season
        if date.month in [12, 1, 2]:
            features['season'] = 0
        elif date.month in [3, 4, 5]:
            features['season'] = 1
        elif date.month in [6, 7, 8]:
            features['season'] = 2
        else:
            features['season'] = 3
        
        features['is_harvest_season'] = 1 if 3 <= date.month <= 11 else 0
        
        # Islamic calendar (simplified - set to 0)
        features['is_ramadan'] = 0
        features['is_eid_fitr'] = 0
        features['is_eid_adha'] = 0
        features['is_islamic_holiday'] = 0
        
        # Geographic
        features['distance_from_capital'] = haversine_distance(latitude, longitude)
        features['is_coastal'] = 1 if latitude > 35.5 else 0
        
        # Product characteristics
        perishable_kw = ['Potato', 'Tomato', 'Onion', 'Egg', 'Milk', 'Meat', 'Fish', 'Chicken']
        imported_kw = ['Wheat', 'Rice', 'Sugar', 'Oil', 'Tea', 'Coffee', 'Pasta']
        staple_kw = ['Bread', 'Rice', 'Potato', 'Wheat flour', 'Pasta', 'Oil', 'Sugar', 'Milk']
        
        features['is_perishable'] = 1 if any(kw in commodity for kw in perishable_kw) else 0
        features['is_imported'] = 1 if any(kw in commodity for kw in imported_kw) else 0
        features['is_staple'] = 1 if any(kw in commodity for kw in staple_kw) else 0
        
        # Encode categorical variables
        try:
            features['category_encoded'] = le_category.transform([category])[0]
        except:
            features['category_encoded'] = 0
        
        try:
            features['commodity_encoded'] = le_commodity.transform([commodity])[0]
        except:
            features['commodity_encoded'] = 0
        
        # Historical price features
        features['reg_hist_mean'] = reg_hist_mean
        features['reg_hist_std'] = reg_hist_std
        features['reg_hist_min'] = reg_hist_min
        features['reg_hist_max'] = reg_hist_max
        features['reg_hist_median'] = reg_hist_median
        features['reg_price_lag1'] = reg_price_lag1
        features['reg_price_lag2'] = reg_price_lag2
        features['reg_price_lag3'] = reg_price_lag3
        features['reg_price_change_3'] = reg_price_change_3
        features['reg_price_change_7'] = reg_price_change_7
        features['reg_rolling_mean_7'] = reg_rolling_mean_7
        features['reg_rolling_mean_30'] = reg_rolling_mean_30
        features['reg_volatility'] = (reg_hist_std / reg_hist_mean) if reg_hist_mean > 0 else 0
        features['reg_price_vs_hist'] = (reg_price_lag1 - reg_hist_mean) / (reg_hist_std + 0.01)
        features['days_since_first_obs'] = days_since_first
        
        # Create DataFrame
        X_new = pd.DataFrame([features])
        
        # Ensure all required features are present
        for col in feature_columns:
            if col not in X_new.columns:
                X_new[col] = 0
        
        X_new = X_new[feature_columns]
        X_new = X_new.fillna(0)
        
        # Make prediction
        predicted_price = float(model.predict(X_new)[0])
        
        # Calculate confidence interval (±1 std of model error)
        model_error = model_package['performance']['test_mae']
        confidence_lower = max(0, predicted_price - model_error)
        confidence_upper = predicted_price + model_error
        
        # Build response
        response = {
            'success': True,
            'prediction': {
                'price_per_kg': round(predicted_price, 2),
                'currency': 'DZD',
                'confidence_interval': {
                    'lower': round(confidence_lower, 2),
                    'upper': round(confidence_upper, 2)
                }
            },
            'input': {
                'commodity': commodity,
                'category': category,
                'date': date_str,
                'latitude': latitude,
                'longitude': longitude
            },
            'historical_context': {
                'data_source': data_source,
                'historical_mean': round(reg_hist_mean, 2),
                'historical_std': round(reg_hist_std, 2),
                'last_observed_price': round(reg_price_lag1, 2),
                'observations_used': len(hist_data)
            },
            'model_info': {
                'model_type': model_package['model_name'],
                'test_mae': round(model_package['performance']['test_mae'], 2),
                'test_r2': round(model_package['performance']['test_r2'], 4)
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/commodities', methods=['GET'])
def list_commodities():
    """List all available commodities and categories"""
    commodities = sorted(df_reg['commodity'].unique().tolist())
    categories = sorted(df_reg['category'].unique().tolist())
    
    return jsonify({
        'success': True,
        'commodities': commodities,
        'categories': categories,
        'total_commodities': len(commodities),
        'total_categories': len(categories)
    }), 200


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_type': model_package['model_name'],
        'historical_data_loaded': len(df_reg) > 0
    }), 200


if __name__ == '__main__':
    print("\n" + "="*80)
    print("PRICE PREDICTION API - STARTING")
    print("="*80)
    print(f"\nModel: {model_package['model_name']}")
    print(f"Test MAE: {model_package['performance']['test_mae']:.2f} DZD/kg")
    print(f"Historical data: {len(df_reg)} observations")
    print(f"Date range: {df_reg['date'].min().date()} to {df_reg['date'].max().date()}")
    print("\nEndpoints:")
    print("  POST /predict - Predict commodity price")
    print("  GET  /commodities - List available commodities")
    print("  GET  /health - Health check")
    print("\nStarting server on http://127.0.0.1:5000")
    print("="*80 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)