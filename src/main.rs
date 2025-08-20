// main.rs

// Estrutura para armazenar os coeficientes da regressão linear
#[derive(Debug, PartialEq)]
pub struct LinearRegressionModel {
    pub slope: f64,      // Coeficiente angular (a)
    pub intercept: f64,  // Coeficiente linear (b)
}

// Implementa a regressão linear de forma "pura"
// Recebe os dados de uma série temporal (valores y) e retorna o modelo
pub fn fit(data: &[f64]) -> Result<LinearRegressionModel, &'static str> {
    let n = data.len() as f64;
    
    // O modelo de regressão linear exige pelo menos 2 pontos de dados
    if n < 2.0 {
        return Err("A regressão linear requer pelo menos 2 pontos de dados.");
    }

    // Calcula as somas
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xy = 0.0;
    let mut sum_x2 = 0.0;

    for (i, &y) in data.iter().enumerate() {
        let x = i as f64; // O tempo (x) é o índice do array
        sum_x += x;
        sum_y += y;
        sum_xy += x * y;
        sum_x2 += x * x;
    }

    // Calcula a inclinação (slope) e o intercepto
    let slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x);
    let intercept = (sum_y - slope * sum_x) / n;

    Ok(LinearRegressionModel { slope, intercept })
}

// Calcula o Erro Quadrático Médio (MSE)
pub fn mean_squared_error(model: &LinearRegressionModel, data: &[f64]) -> Result<f64, &'static str> {
    if data.is_empty() {
        return Err("O conjunto de dados não pode ser vazio.");
    }

    let n = data.len() as f64;
    let mut sum_squared_error = 0.0;

    for (i, &y_actual) in data.iter().enumerate() {
        let x = i as f64;
        let y_predicted = model.slope * x + model.intercept;
        let error = y_actual - y_predicted;
        sum_squared_error += error * error;
    }

    Ok(sum_squared_error / n)
}

// Calcula o Coeficiente de Determinação (R-quadrado)
pub fn r_squared(model: &LinearRegressionModel, data: &[f64]) -> Result<f64, &'static str> {
    if data.len() < 2 {
        return Err("O cálculo de R² requer pelo menos 2 pontos de dados.");
    }
    
    let n = data.len() as f64;
    let sum_y: f64 = data.iter().sum();
    let mean_y = sum_y / n;

    let mut ss_total = 0.0;
    let mut ss_residual = 0.0;

    for (i, &y_actual) in data.iter().enumerate() {
        let x = i as f64;
        let y_predicted = model.slope * x + model.intercept;
        
        ss_total += (y_actual - mean_y).powi(2);
        ss_residual += (y_actual - y_predicted).powi(2);
    }
    
    // VERIFICAÇÃO ADICIONADA: se a variância total for zero, R² não pode ser calculado.
    if ss_total == 0.0 {
        return Err("A variância dos dados é zero, R² não pode ser calculado.");
    }
    
    Ok(1.0 - (ss_residual / ss_total))
}

// Realiza uma previsão para um período futuro
pub fn predict(model: &LinearRegressionModel, periods_ahead: u32) -> f64 {
    // A previsão é baseada no último ponto do nosso conjunto de dados
    let x = periods_ahead as f64;
    model.slope * x + model.intercept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_correct_coefficients() {
        // Dados de teste para uma linha reta: y = 2x + 1
        let data = [1.0, 3.0, 5.0, 7.0, 9.0];
        let model = fit(&data).unwrap();

        // Verifica se os coeficientes estão corretos (com uma pequena margem de erro)
        assert!((model.slope - 2.0).abs() < 1e-9);
        assert!((model.intercept - 1.0).abs() < 1e-9);
    }
    
    #[test]
    fn test_fit_with_empty_data() {
        let data: Vec<f64> = vec![];
        let result = fit(&data);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "A regressão linear requer pelo menos 2 pontos de dados.");
    }

    #[test]
    fn test_mean_squared_error_calculation() {
        let data = [1.0, 3.0, 5.0, 7.0, 9.0];
        let model = fit(&data).unwrap();
        let mse = mean_squared_error(&model, &data).unwrap();
        // Para uma linha reta perfeita, o MSE deve ser 0
        assert!((mse - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_r_squared_calculation() {
        let data = [1.0, 3.0, 5.0, 7.0, 9.0];
        let model = fit(&data).unwrap();
        let r2 = r_squared(&model, &data).unwrap();
        // Para uma linha reta perfeita, o R² deve ser 1
        assert!((r2 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_r_squared_with_zero_variance() {
        // Dados sem variância, r² é indefinido
        let data = [5.0, 5.0, 5.0, 5.0];
        let result = r_squared(&fit(&data).unwrap(), &data);
        assert!(result.is_err());
        // Adicionada verificação para a mensagem de erro esperada
        assert_eq!(result.unwrap_err(), "A variância dos dados é zero, R² não pode ser calculado.");
    }

    #[test]
    fn test_prediction_accuracy() {
        // Dados de teste para uma linha reta y = 2x + 1
        let data = [1.0, 3.0, 5.0];
        let model = fit(&data).unwrap();

        // O próximo ponto seria 7.0
        let prediction = predict(&model, 3);
        assert!((prediction - 7.0).abs() < 1e-9);
    }
}