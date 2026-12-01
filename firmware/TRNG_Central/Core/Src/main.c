/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
I2C_HandleTypeDef hi2c1;

SPI_HandleTypeDef hspi1;

TIM_HandleTypeDef htim2;

UART_HandleTypeDef huart1;
UART_HandleTypeDef huart2;
UART_HandleTypeDef huart3;

/* USER CODE BEGIN PV */

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_I2C1_Init(void);
static void MX_SPI1_Init(void);
static void MX_TIM2_Init(void);
static void MX_USART1_UART_Init(void);
static void MX_USART2_UART_Init(void);
static void MX_USART3_UART_Init(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
uint8_t lcd_addr = 0x27 << 1;

void LCD_SendNibble(uint8_t nibble) {
    uint8_t up = nibble & 0xF0;
    uint8_t arr[2] = {
        up | 0x08 | 0x04,
        up | 0x08
    };
    HAL_I2C_Master_Transmit(&hi2c1, lcd_addr, arr, 2, 100);
}

void LCD_SendInternal(uint8_t data, uint8_t flags) {
    uint8_t up = data & 0xF0;
    uint8_t lo = (data << 4) & 0xF0;
    uint8_t arr[4] = {
        up | flags | 0x08 | 0x04,
        up | flags | 0x08,
        lo | flags | 0x08 | 0x04,
        lo | flags | 0x08
    };
    HAL_I2C_Master_Transmit(&hi2c1, lcd_addr, arr, 4, 100);
}

void LCD_Cmd(uint8_t cmd) { LCD_SendInternal(cmd, 0x00); }
void LCD_Data(uint8_t data) { LCD_SendInternal(data, 0x01); }

void LCD_Init(void) {
    if (HAL_I2C_IsDeviceReady(&hi2c1, 0x27 << 1, 2, 50) == HAL_OK) {
        lcd_addr = 0x27 << 1;
    } else if (HAL_I2C_IsDeviceReady(&hi2c1, 0x3F << 1, 2, 50) == HAL_OK) {
        lcd_addr = 0x3F << 1;
    }
    HAL_Delay(50);
    LCD_SendNibble(0x30); HAL_Delay(5);
    LCD_SendNibble(0x30); HAL_Delay(1);
    LCD_SendNibble(0x30); HAL_Delay(10);
    LCD_SendNibble(0x20); HAL_Delay(10);

    LCD_Cmd(0x28); // 2 рядки, шрифт 5x8
    LCD_Cmd(0x0C); // Дисплей увімкнено, курсор вимкнено
    LCD_Cmd(0x06); // Зсув курсора вправо
    LCD_Cmd(0x01); // Очищення екрана
    HAL_Delay(5);
}

void LCD_SetCursor(uint8_t col, uint8_t row) {
    LCD_Cmd((row == 0) ? (0x80 + col) : (0xC0 + col));
}

void LCD_Print(char *str) {
    while (*str) {
        LCD_Data((uint8_t)(*str++));
    }
}

/* --- Датчик струму та напруги INA3221 --- */
#define INA3221_SHUNT_MOHM 100 // Опір шунта на платі в мОм (100 = 0.1 Ом, маркування R100)

uint8_t ina_addr = 0;
uint16_t ina_id = 0;

uint16_t INA3221_ReadReg(uint8_t reg_addr) {
    uint8_t tx[1] = {reg_addr};
    uint8_t buf[2] = {0, 0};
    if (HAL_I2C_Master_Transmit(&hi2c1, ina_addr, tx, 1, 50) != HAL_OK) return 0;
    if (HAL_I2C_Master_Receive(&hi2c1, ina_addr, buf, 2, 50) != HAL_OK) return 0;
    return ((uint16_t)buf[0] << 8) | buf[1];
}

void INA3221_Init(void) {
    for (uint8_t addr = 0x40; addr <= 0x43; addr++) {
        if (HAL_I2C_IsDeviceReady(&hi2c1, addr << 1, 2, 50) == HAL_OK) {
            ina_addr = addr << 1;
            // Примусово вмикаємо всі 3 канали в безперервному режимі (регістр 0x00 = 0x7127)
            uint8_t cfg[3] = {0x00, 0x71, 0x27};
            HAL_I2C_Master_Transmit(&hi2c1, ina_addr, cfg, 3, 50);
            ina_id = INA3221_ReadReg(0xFF); // Для INA3221 має повернути 0x3220
            break;
        }
    }
}

void INA3221_ReadChannel(uint8_t ch, int *bus_mv, int *curr_ma) {
    uint8_t shunt_reg = 0x01 + (ch * 2); // 0x01, 0x03, 0x05
    uint8_t bus_reg   = 0x02 + (ch * 2); // 0x02, 0x04, 0x06

    int16_t raw_bus = (int16_t)INA3221_ReadReg(bus_reg);
    if (raw_bus < 0) raw_bus = 0;
    *bus_mv = (raw_bus / 8) * 8; // 1 біт = 8 мВ

    int16_t raw_shunt = (int16_t)INA3221_ReadReg(shunt_reg);
    int shunt_uv = (raw_shunt / 8) * 40; // 1 біт = 40 мкВ
    *curr_ma = shunt_uv / INA3221_SHUNT_MOHM;
}

/* --- Неблокуюче читання байта з UART --- */
uint8_t UART_PollByte(UART_HandleTypeDef *huart, uint8_t *out) {
    if (__HAL_UART_GET_FLAG(huart, UART_FLAG_ORE)) {
        __HAL_UART_CLEAR_OREFLAG(huart);
    }
    if (__HAL_UART_GET_FLAG(huart, UART_FLAG_RXNE)) {
        *out = (uint8_t)(huart->Instance->DR & 0xFF);
        return 1;
    }
    return 0;
}
/* USER CODE END 0 */
/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_I2C1_Init();
  MX_SPI1_Init();
  MX_TIM2_Init();
  MX_USART1_UART_Init();
  MX_USART2_UART_Init();
  MX_USART3_UART_Init();
  /* USER CODE BEGIN 2 */
   LCD_Init();
   INA3221_Init();

   uint8_t screen_mode = 1;
   uint8_t top_ch = 0;
   uint8_t b1_prev = 1;
   uint8_t b2_prev = 1;

   uint32_t u1_cnt = 0;
   uint32_t u2_cnt = 0;
   uint32_t u3_cnt = 0;

   uint32_t u1_last_ms = 0;
   uint32_t u2_last_ms = 0;
   uint32_t u3_last_ms = 0;
   uint32_t last_port = 0;
   uint32_t last_byte = 0;

   uint32_t last_lcd_ms = 0;
   uint32_t last_ping_ms = 0;
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
uint32_t now = HAL_GetTick();
    uint8_t rx = 0;

    // 1. Прийом даних із трьох портів UART
    while (UART_PollByte(&huart1, &rx)) {
        u1_cnt++;
        last_port = 1;
        last_byte = rx;
        u1_last_ms = now;
        HAL_GPIO_TogglePin(GPIOA, GPIO_PIN_0);
    }
    while (UART_PollByte(&huart2, &rx)) {
        u2_cnt++;
        last_port = 2;
        last_byte = rx;
        u2_last_ms = now;
        HAL_GPIO_TogglePin(GPIOA, GPIO_PIN_1);
    }
    while (UART_PollByte(&huart3, &rx)) {
        u3_cnt++;
        last_port = 3;
        last_byte = rx;
        u3_last_ms = now;
        HAL_GPIO_TogglePin(GPIOB, GPIO_PIN_8);
    }

    // Гасимо світлодіоди, якщо потік зупинився понад 250 мс
    if (now - u1_last_ms > 250) HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0, GPIO_PIN_RESET);
    if (now - u2_last_ms > 250) HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);
    if (now - u3_last_ms > 250) HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8, GPIO_PIN_RESET);

    // 2. Тестовий імпульс 0x55 ('U') раз на 500 мс (для перевірки перемичкою TX-RX)
    if (now - last_ping_ms >= 500) {
        last_ping_ms = now;
        uint8_t ping = 0x55;
        HAL_UART_Transmit(&huart1, &ping, 1, 5);
        HAL_UART_Transmit(&huart2, &ping, 1, 5);
        HAL_UART_Transmit(&huart3, &ping, 1, 5);
    }

    // 3. Кнопки: PB13 перемикає екран (UART / INA3221), PB12 — канали INA3221
    uint8_t b1 = HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_12);
    uint8_t b2 = HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_13);

    if (b2 == GPIO_PIN_RESET && b2_prev == GPIO_PIN_SET) {
        screen_mode = !screen_mode;
        last_lcd_ms = 0;
        HAL_Delay(30);
    }
    if (b1 == GPIO_PIN_RESET && b1_prev == GPIO_PIN_SET && screen_mode == 0) {
        top_ch = (top_ch == 0) ? 1 : 0;
        last_lcd_ms = 0;
        HAL_Delay(30);
    }
    b1_prev = b1;
    b2_prev = b2;

    // 4. Оновлення екрана 1602 раз на 200 мс
    if (now - last_lcd_ms >= 200) {
        last_lcd_ms = now;
        char line1[20], line2[20];

        if (screen_mode == 1) {
            snprintf(line1, sizeof(line1), "U1:%04lu  U2:%04lu", u1_cnt % 10000, u2_cnt % 10000);
            if (last_port > 0) {
                snprintf(line2, sizeof(line2), "U3:%04lu  L%d:%02X  ", u3_cnt % 10000, last_port, last_byte);
            } else {
                snprintf(line2, sizeof(line2), "U3:%04lu  RX:--  ", u3_cnt % 10000);
            }
        } else {
            int mv1 = 0, ma1 = 0, mv2 = 0, ma2 = 0;
            INA3221_ReadChannel(top_ch, &mv1, &ma1);
            INA3221_ReadChannel(top_ch + 1, &mv2, &ma2);
            snprintf(line1, sizeof(line1), "%d: %d.%02dV %4dmA ", top_ch + 1, mv1 / 1000, (mv1 % 1000) / 10, ma1);
            snprintf(line2, sizeof(line2), "%d: %d.%02dV %4dmA ", top_ch + 2, mv2 / 1000, (mv2 % 1000) / 10, ma2);
        }
        LCD_SetCursor(0, 0);
        LCD_Print(line1);
        LCD_SetCursor(0, 1);
        LCD_Print(line2);
    }

	  HAL_GPIO_TogglePin(GPIOA, GPIO_PIN_0);
	  HAL_GPIO_TogglePin(GPIOA, GPIO_PIN_1);
	  HAL_GPIO_TogglePin(GPIOB, GPIO_PIN_8);
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.HSEPredivValue = RCC_HSE_PREDIV_DIV1;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLMUL = RCC_PLL_MUL9;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.ClockSpeed = 100000;
  hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_2;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief SPI1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI1_Init(void)
{

  /* USER CODE BEGIN SPI1_Init 0 */

  /* USER CODE END SPI1_Init 0 */

  /* USER CODE BEGIN SPI1_Init 1 */

  /* USER CODE END SPI1_Init 1 */
  /* SPI1 parameter configuration*/
  hspi1.Instance = SPI1;
  hspi1.Init.Mode = SPI_MODE_MASTER;
  hspi1.Init.Direction = SPI_DIRECTION_2LINES;
  hspi1.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi1.Init.CLKPolarity = SPI_POLARITY_LOW;
  hspi1.Init.CLKPhase = SPI_PHASE_1EDGE;
  hspi1.Init.NSS = SPI_NSS_SOFT;
  hspi1.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_16;
  hspi1.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi1.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi1.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi1.Init.CRCPolynomial = 10;
  if (HAL_SPI_Init(&hspi1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN SPI1_Init 2 */

  /* USER CODE END SPI1_Init 2 */

}

/**
  * @brief TIM2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_TIM2_Init(void)
{

  /* USER CODE BEGIN TIM2_Init 0 */

  /* USER CODE END TIM2_Init 0 */

  TIM_ClockConfigTypeDef sClockSourceConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  /* USER CODE BEGIN TIM2_Init 1 */

  /* USER CODE END TIM2_Init 1 */
  htim2.Instance = TIM2;
  htim2.Init.Prescaler = 71;
  htim2.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim2.Init.Period = 65535;
  htim2.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim2.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
  if (HAL_TIM_Base_Init(&htim2) != HAL_OK)
  {
    Error_Handler();
  }
  sClockSourceConfig.ClockSource = TIM_CLOCKSOURCE_INTERNAL;
  if (HAL_TIM_ConfigClockSource(&htim2, &sClockSourceConfig) != HAL_OK)
  {
    Error_Handler();
  }
  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim2, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN TIM2_Init 2 */

  /* USER CODE END TIM2_Init 2 */

}

/**
  * @brief USART1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART1_UART_Init(void)
{

  /* USER CODE BEGIN USART1_Init 0 */

  /* USER CODE END USART1_Init 0 */

  /* USER CODE BEGIN USART1_Init 1 */

  /* USER CODE END USART1_Init 1 */
  huart1.Instance = USART1;
  huart1.Init.BaudRate = 19200;
  huart1.Init.WordLength = UART_WORDLENGTH_8B;
  huart1.Init.StopBits = UART_STOPBITS_1;
  huart1.Init.Parity = UART_PARITY_NONE;
  huart1.Init.Mode = UART_MODE_TX_RX;
  huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART1_Init 2 */

  /* USER CODE END USART1_Init 2 */

}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{

  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 19200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */

  /* USER CODE END USART2_Init 2 */

}

/**
  * @brief USART3 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART3_UART_Init(void)
{

  /* USER CODE BEGIN USART3_Init 0 */

  /* USER CODE END USART3_Init 0 */

  /* USER CODE BEGIN USART3_Init 1 */

  /* USER CODE END USART3_Init 1 */
  huart3.Instance = USART3;
  huart3.Init.BaudRate = 19200;
  huart3.Init.WordLength = UART_WORDLENGTH_8B;
  huart3.Init.StopBits = UART_STOPBITS_1;
  huart3.Init.Parity = UART_PARITY_NONE;
  huart3.Init.Mode = UART_MODE_TX_RX;
  huart3.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart3.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart3) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART3_Init 2 */

  /* USER CODE END USART3_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_0|GPIO_PIN_1|GPIO_PIN_4, GPIO_PIN_RESET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOB, GPIO_PIN_8, GPIO_PIN_RESET);

  /*Configure GPIO pins : PA0 PA1 PA4 */
  GPIO_InitStruct.Pin = GPIO_PIN_0|GPIO_PIN_1|GPIO_PIN_4;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /*Configure GPIO pins : PB12 PB13 PB14 */
  GPIO_InitStruct.Pin = GPIO_PIN_12|GPIO_PIN_13|GPIO_PIN_14;
  GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /*Configure GPIO pin : PA8 */
  GPIO_InitStruct.Pin = GPIO_PIN_8;
  GPIO_InitStruct.Mode = GPIO_MODE_IT_FALLING;
  GPIO_InitStruct.Pull = GPIO_PULLUP;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /*Configure GPIO pin : PB8 */
  GPIO_InitStruct.Pin = GPIO_PIN_8;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /* EXTI interrupt init*/
  HAL_NVIC_SetPriority(EXTI9_5_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(EXTI9_5_IRQn);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
