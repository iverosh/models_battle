import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from catboost import CatBoostRegressor
from prophet import Prophet
import optuna
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesForecaster:
    def __init__(self, horizon):
        self.horizon = horizon
        self.models = {}
        self.best_sarimax_params = None
        
    def _objective_sarimax(self, trial, y):
        p = trial.suggest_int('p', 0, 3)
        d = trial.suggest_int('d', 0, 2)
        q = trial.suggest_int('q', 0, 3)
        P = trial.suggest_int('P', 0, 2)
        D = trial.suggest_int('D', 0, 1)
        Q = trial.suggest_int('Q', 0, 2)
        s = trial.suggest_categorical('s', [0, 7, 12]) 
        
        if s == 0:
            P = D = Q = 0
        
        try:
            tscv = TimeSeriesSplit(n_splits=3)
            scores = []
            
            for train_index, test_index in tscv.split(y):
                y_train, y_test = y[train_index], y[test_index]
                
                model = SARIMAX(y_train, 
                               order=(p, d, q), 
                               seasonal_order=(P, D, Q, s),
                               enforce_stationarity=False,
                               enforce_invertibility=False)
                model_fit = model.fit(disp=False)
                
                forecast = model_fit.forecast(steps=len(y_test))
                rmse = np.sqrt(mean_squared_error(y_test, forecast))
                scores.append(rmse)
            
            return np.mean(scores)
            
        except Exception as e:
            return float('inf')
    
    def _optimize_sarimax(self, y, n_trials=20):
        print("   Начало оптимизации SARIMAX с Optuna")
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: self._objective_sarimax(trial, y), n_trials=n_trials)
        
        print(f"   Лучшие параметры SARIMAX: {study.best_params}")
        print(f"   Лучшее RMSE: {study.best_value:.4f}")
        
        return study.best_params
    
    def fit(self, y):
        self.original_index = y.index
        self.has_datetime_index = isinstance(self.original_index, pd.DatetimeIndex)
        
        if not self.has_datetime_index:
            start_date = pd.Timestamp('2000-01-01')
            dates = pd.date_range(start=start_date, periods=len(y), freq='D')
            y_temp = pd.Series(y.values, index=dates)
        else:
            y_temp = y.copy()
            inferred_freq = pd.infer_freq(y_temp.index)
            if inferred_freq is not None:
                y_temp = y_temp.asfreq(inferred_freq)
            else:
                y_temp = y_temp.ffill()
        
        self.y = y_temp
        self.y_values = self.y.values  
        
        
        df_prophet = pd.DataFrame({'ds': self.y.index, 'y': self.y.values})
        
        # Подготовка данных для моделей на лагах 
        max_lags = min(15, len(y) // 2)  
        self._prepare_lagged_data(max_lags)
        
        print("> Обучение моделей")
        
        # 1. Prophet
        try:
            daily_seasonality = self.has_datetime_index and (pd.infer_freq(self.y.index) == 'D')
            model_prophet = Prophet(daily_seasonality=daily_seasonality,
                                   yearly_seasonality='auto',
                                   weekly_seasonality=self.has_datetime_index)
            model_prophet.fit(df_prophet)
            self.models['prophet'] = model_prophet
            print("   Модель Prophet обучена.")
        except Exception as e:
            print(f"   Ошибка обучения Prophet: {e}")
        
        # 2. SARIMAX 
        try:
            best_params = self._optimize_sarimax(self.y_values, n_trials=30)
            self.best_sarimax_params = best_params
            
           
            model_sarimax = SARIMAX(self.y_values,
                                   order=(best_params['p'], best_params['d'], best_params['q']),
                                   seasonal_order=(best_params['P'], best_params['D'], best_params['Q'], best_params['s']),
                                   enforce_stationarity=False,
                                   enforce_invertibility=False)
            model_sarimax_fit = model_sarimax.fit(disp=False)
            self.models['sarimax'] = model_sarimax_fit
            print("   Модель SARIMAX обучена.")
        except Exception as e:
            print(f"   Ошибка обучения SARIMAX: {e}")
        
        # 3. HoltWinters
        try:
            seasonal_periods = 7 if self.has_datetime_index else 1
            model_es = ExponentialSmoothing(self.y_values,
                                          trend='add',
                                          seasonal='add' if self.has_datetime_index else None,
                                          seasonal_periods=seasonal_periods).fit()
            self.models['HW'] = model_es
            print("   Модель Exponential Smoothing обучена.")
        except Exception as e:
            print(f"   Ошибка обучения Exponential Smoothing: {e}")
        
        # 4. Linear Regression на лагах
        try:
            model_lr = LinearRegression()
            model_lr.fit(self.X_lag_train, self.y_lag_train)
            self.models['linear_regression'] = model_lr
            print("   Модель Linear Regression обучена.")
        except Exception as e:
            print(f"   Ошибка обучения Linear Regression: {e}")
        
        # 5. CatBoost на лагах
        try:
            model_catboost = CatBoostRegressor(iterations=1000,
                                              learning_rate=0.1,
                                              depth=6,
                                              loss_function='RMSE',
                                              verbose=False,
                                              early_stopping_rounds=50,
                                              random_seed=42)
            
            
            tscv = TimeSeriesSplit(n_splits=3)
            best_score = float('inf')
            best_model = None
            
            for train_index, test_index in tscv.split(self.X_lag_train):
                X_train, X_test = self.X_lag_train.iloc[train_index], self.X_lag_train.iloc[test_index]
                y_train, y_test = self.y_lag_train.iloc[train_index], self.y_lag_train.iloc[test_index]
                
                model = CatBoostRegressor(iterations=1000,
                                         learning_rate=0.1,
                                         depth=6,
                                         loss_function='RMSE',
                                         verbose=False,
                                         early_stopping_rounds=50,
                                         random_seed=42)
                
                model.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=False)
                
                
                score = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
                if score < best_score:
                    best_score = score
                    best_model = model
            
            
            best_model.fit(self.X_lag_train, self.y_lag_train, verbose=False)
            self.models['catboost'] = best_model
            print(f"   Модель CatBoost обучена. Best validation RMSE: {best_score:.4f}")
            
        except Exception as e:
            print(f"   Ошибка обучения CatBoost: {e}")
        
        
        if not self.models:
            raise Exception("Ни одна из моделей не была успешно обучена((")
    
    def _prepare_lagged_data(self, n_lags):
        df_lags = pd.DataFrame({'y': self.y_values})
        
        
        for i in range(1, n_lags + 1):
            df_lags[f'lag_{i}'] = df_lags['y'].shift(i)
        
        
        df_lags['rolling_mean_7'] = df_lags['y'].rolling(window=min(7, len(df_lags))).mean()
        df_lags['rolling_std_7'] = df_lags['y'].rolling(window=min(7, len(df_lags))).std()
        
        self.df_lags = df_lags.dropna()
        self.X_lag_train = self.df_lags.drop('y', axis=1)
        self.y_lag_train = self.df_lags['y']
        
        
        self.last_known_values = self.y_values[-n_lags:][::-1].copy()
        self.last_known_features = self.X_lag_train.iloc[-1:].values.flatten()
        
    def predict(self):
        all_forecasts = []
        future_dates = pd.date_range(start=self.y.index[-1] + pd.Timedelta(days=1), periods=self.horizon, freq='D')
        
        print(f"> Получение прогнозов от {len(self.models)} моделей")
        
        # 1. Прогноз Prophet
        if 'prophet' in self.models:
            try:
                future_df = pd.DataFrame({'ds': future_dates})
                forecast_prophet = self.models['prophet'].predict(future_df)['yhat'].values
                
            except Exception as e:
                print(f"   Ошибка прогноза Prophet: {e}")
        
        # 2. Прогноз SARIMAX
        if 'sarimax' in self.models:
            try:
                forecast_sarimax = self.models['sarimax'].forecast(steps=self.horizon)
                
                forecast_sarimax = np.array(forecast_sarimax).flatten()
            except Exception as e:
                print(f"   Ошибка прогноза SARIMAX: {e}")
        
        # 3. Прогноз Exponential Smoothing
        if 'HW' in self.models:
            try:
                forecast_hw = self.models['exp_smoothing'].forecast(steps=self.horizon)
                forecast_hw = np.array(forecast_hw).flatten()
            except Exception as e:
                print(f"   Ошибка прогноза Exponential Smoothing: {e}")
        
        # 4. Прогноз Linear Regression (рекурсивный)
        if 'linear_regression' in self.models:
            try:
                forecast_lr = []
                current_x = self.last_known_values.copy()
                
                for _ in range(self.horizon):
                    next_pred = self.models['linear_regression'].predict(current_x.reshape(1, -1))[0]
                    forecast_lr.append(float(next_pred))  # Явное преобразование к float
                    current_x = np.roll(current_x, shift=-1)
                    current_x[-1] = next_pred
                
                forecast_lr = np.array(forecast_lr)
            except Exception as e:
                print(f"   Ошибка прогноза Linear Regression: {e}")
        
        # 5. Прогноз CatBoost (рекурсивный)
        if 'catboost' in self.models:
            try:
                forecast_catboost = []
                current_features = self.last_known_features.copy()
                
                for _ in range(self.horizon):
                    
                    next_pred = self.models['catboost'].predict(current_features.reshape(1, -1))[0]
                    forecast_catboost.append(float(next_pred))  
                    
                    current_features = np.roll(current_features, shift=1)
                    current_features[0] = next_pred  
                
                forecast_catboost = np.array(forecast_catboost)
            except Exception as e:
                print(f"   Ошибка прогноза CatBoost: {e}")
        
        
        if not all_forecasts:
            raise Exception("Ни одна модель не дала прогноз!")
        
        lengths = [len(f) for f in all_forecasts]
        if len(set(lengths)) > 1:
            print(f"Предупреждение: Прогнозы имеют разную длину: {lengths}")
            
            valid_forecasts = [f for f in all_forecasts if len(f) == self.horizon]
            if not valid_forecasts:
                # Если все прогнозы неправильной длины, возьмем самый длинный и обрежем
                longest_forecast = all_forecasts[np.argmax(lengths)]
                valid_forecasts = [longest_forecast[:self.horizon]]
            all_forecasts = valid_forecasts
        
        print(f"> Усреднение {len(all_forecasts)} прогнозов")
        ensemble_forecast = np.mean(all_forecasts, axis=0)
        print("> Прогнозы усреднены (ансамблирование).")
        
        return ensemble_forecast

def main():
    file_path = "/content/cpi1991-2025.xlsx"
    horizon = 14
    
    data = pd.read_excel(file_path)
    ts = data["Значение"]
    
    forecaster = TimeSeriesForecaster(horizon=horizon)
    forecaster.fit(ts)
    
    forecast_values = forecaster.predict()
    
    output_df = pd.DataFrame(forecast_values)
    output_file = f"/content/output.csv"
    output_df.to_csv(output_file, index=False, header=False)
    print(f"Прогноз сохранен в файл: {output_file}")
    print("Готово к отправке!")

main()