import numpy as np
import pandas as pd

# simple_returns
def simple_returns(prices):
    s_returns = prices / prices.shift(1) - 1
    return s_returns.dropna()

#Logarithmic returns
def log_returns(prices):
    l_returns = np.log(prices / prices.shift(1))
    return l_returns.dropna()
#Expected returns

def expected_return(returns):
    mu = returns.mean()
    return mu
#Sample Variance
def variance(returns):
    var = returns.var(ddof=1)
    return var
#Daily Volatility
def volatitly(returns):
    sigma = np.sqrt(variance(returns))
    return sigma 
#Anualized volatility
def annualized_volatilityy(returns, periods = 252):
    sigma = volatitly(returns)
    return sigma * np.sqrt(periods)
#Skewness
def skewness(returns):
    gamma_1 = returns.skew()
    return gamma_1
#kurtosis
def kurtosis(returns):
    gamma_2 =  returns.kurt()
    return gamma_2


#######################################################
def covariance_matrix(returns):
    returns = returns.dropna()
    T, n = returns.shape
    if T < 2 or n == 0 :
        raise ValueError("Insuficient Data")
    mu = expected_return(returns)
    X_c = (returns - mu ).to_numpy()
    sigma = (X_c.T @ X_c)/ (T - 1)
    return pd.DataFrame(sigma,index = returns.columns, columns = returns.columns)
#Annualized covariance matrix
def annualized_covmatrix(returns,periods=252):                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
    sigma = covariance_matrix(returns)
    return sigma * periods
