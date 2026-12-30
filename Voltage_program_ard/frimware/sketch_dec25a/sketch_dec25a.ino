#include <SPI.h>
#include <Wire.h>
#include <SdFat.h>
#include <INA226.h>
#include <LiquidCrystal_I2C.h>

INA226 inaIn(0x40);
INA226 inaOut(0x41);
LiquidCrystal_I2C lcd(0x27, 16, 2);

// MicroSd
const uint8_t SD_CS = PB12;
SPIClass SPI_2(PB15, PB14, PB13);

SdFs sd;
FsFile logFile;
bool sd_flag = false;

// INA226: вхідний датчик необов'язковий
bool inaInOk = false;

// values: [0] U_in, [1] U_out, [2] I_in, [3] I_out
float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};

// Consts time
unsigned long last_time = 0;
unsigned long last_time_lcd = 0;
const uint16_t PERIOD = 500;
const uint16_t PERIOD_LCD = 500;
const uint8_t PERIOD_BTN = 30;

// Step Voltage
float counter_v = 0.0f;
const float V_MAX = 19.3f;
const float I_MAX = 4.0f;
const float STEP_V = 0.05f;
const float CAL_V0 = 19.859f;
const uint16_t DAC_OFF = 2400;
const float V_OFF_MAX = 0.1f;
const float I_SOF_LIMITED = 10.0f;
const float CAL_SLOPE = 0.0088554f;
const uint16_t WAIT_DISHARGE = 10000;

// H BRIDGE:
// 1. K_TL: Top Left
// 2. K_BR: Bottom Right
// 3. K_TR: Top Right
// 4. K_BL: Bottom Left
//
const uint8_t DAC_CS = PA4;
const uint8_t K_TL = PB10;
const uint8_t K_TR = PB11;
const uint8_t K_BL = PB0;
const uint8_t K_BR = PB1;

enum BridgeState {
  BR_OFF = 1,
  BR_FORWARD = 2,
  BR_REVERSE = 3
};
BridgeState state_h = BridgeState::BR_OFF;

// Buttons
bool backlightOn = true;
const uint8_t BTN_LCD = 1;
const uint8_t BTN_ON_VAH = 2;

struct Button {
  uint8_t pin;
  bool lastRead;
  bool state;
  uint32_t tChange;
};
Button btns[4] = {
  {PA0, false, false, 0},
  {PA1, false, true, 0},
  {PA2, false, false, 0},
  {PA3, false, false, 0}
};

const uint8_t n_btn = sizeof(btns) / sizeof(btns[0]);


//
// DAC Write code:
// 1. SPI Begin -> 2MHz
// 2. Start Frame
// 3. SPI write 16bit
// 4. End Frame
// 5. Clear SPI
//
void dacWrite(uint16_t code) {
  if (code > 4095)
    code = 4095;

  SPI.beginTransaction(SPISettings(2000000, MSBFIRST, SPI_MODE1));
  digitalWrite(DAC_CS, LOW);
  SPI.transfer16(code & 0x0FFF);
  digitalWrite(DAC_CS, HIGH);
  SPI.endTransaction();
}


//
// Wait Stability voltage
//
bool waitOutputOff(uint32_t timeout_ms) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("DISCHARGE");
  lcd.setCursor(0, 1);
  lcd.print("PROCESS");
  uint32_t t_0 = millis();

  while (inaOut.getBusVoltage() > V_OFF_MAX) {
    if (millis() - t_0 > timeout_ms) {
      return false;
    }
  }
  return true;
}


//
// Volts to code DAC
//
uint16_t voltsToCode(float vset) {
  if (vset <= 0.05f) return DAC_OFF;
  float c = (CAL_V0 - vset) / CAL_SLOPE;

  if (c < 0) c = 0;
  if (c >= DAC_OFF) c = DAC_OFF;
  return (uint16_t) (c + 0.5f);
}


//
// Relays OFF
//
void relaysAllOff() {
  digitalWrite(K_TL, HIGH); digitalWrite(K_BR, HIGH);
  digitalWrite(K_TR, HIGH); digitalWrite(K_BL, HIGH);
}


//
// H - Bridge
//
void setBridge(BridgeState state) {
  relaysAllOff();
  delay(50);

  if (state == BridgeState::BR_FORWARD) {
    digitalWrite(K_TL, LOW); digitalWrite(K_BR, LOW);
  }

  if (state == BridgeState::BR_REVERSE) {
    digitalWrite(K_TR, LOW); digitalWrite(K_BL, LOW);
  }
}


//
// Open File -> Create new file
//
bool openFileMicroSd() {
  if (!sd_flag) return false;
  char name[13];

  for (uint16_t i = 0; i < 1000; i++) {
    snprintf(name, sizeof(name), "VAH_%03d.csv", i);
    if (!sd.exists(name)) {
      if (!logFile.open(name, O_WRONLY | O_CREAT))
        return false;

      logFile.println("Event,U_in,U_out,I_in,I_out");

      lcd.clear();
      lcd.setCursor(0, 0);
      lcd.print("NAME FILE:");
      lcd.setCursor(0, 1);
      lcd.print(name);
      delay(1500);
      return true;
    }
  }
  return false;
}


//
// Close file DATA
//
void closeFileMicroSd() {
  if (logFile) logFile.close();
}


//
// Write DATA -> MicroSd
//
void writeDataMicroSd() {
  if (!logFile) return;

  if (state_h == BridgeState::BR_FORWARD)
    logFile.print("FORWARD");
  else
    logFile.print("REVERSE");

  logFile.print(',');
  logFile.print(values[0], 3);
  logFile.print(',');
  logFile.print(values[1], 3);
  logFile.print(',');
  logFile.print(values[2], 3);
  logFile.print(',');
  logFile.println(values[3], 3);
}


//
// Next Branch H - bridge
//
void nextBranch() {
  dacWrite(DAC_OFF);
  counter_v = 0;

  if (!waitOutputOff(WAIT_DISHARGE)) {
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("DISHARGE ERROR");
  }

  if (state_h == BridgeState::BR_FORWARD) {
    state_h = BridgeState::BR_REVERSE;
    setBridge(state_h);
  } else {
    state_h = BridgeState::BR_OFF;
    setBridge(BR_OFF);
    btns[BTN_ON_VAH].state = false;
    closeFileMicroSd();
  }
}


//
// Update LCD
//
void updateLCD() {
  if (millis() - last_time_lcd >= PERIOD_LCD)
  {
    lcd.setCursor(0, 0);
    if (inaInOk) {
      lcd.print("U:");
      lcd.print(values[0], 3);
      lcd.print(",mA:");
      lcd.print(values[2], 1);
    } else {
      lcd.print("IN: no sensor");
    }
    lcd.print("   ");

    lcd.setCursor(0, 1);
    lcd.print("U:");
    lcd.print(values[1], 3);
    lcd.print(",mA:");
    lcd.print(values[3], 1);
    lcd.print("   ");
    last_time_lcd = millis();
  }
}


//
// Update Buttons
//
void updateButtons() {
  for (uint8_t i = 0; i < n_btn; i++) {
    Button &btn_i = btns[i];
    bool p_btn = (digitalRead(btn_i.pin) == LOW);

    if (p_btn != btn_i.lastRead && millis() - btn_i.tChange >= PERIOD_BTN) {
      btn_i.lastRead = p_btn;
      btn_i.tChange = millis();

      if (p_btn)
        btn_i.state = !btn_i.state;
    }
  }
}


//
// Write DATA GET VAH
//
void writeDataVah() {
  float current_out = values[3];

  if (state_h != BridgeState::BR_OFF && millis() - last_time >= PERIOD) {
    if (counter_v > 0)
      writeDataMicroSd();

    if (counter_v >= V_MAX || current_out >= I_SOF_LIMITED) {
      nextBranch();
    } else {
      dacWrite(voltsToCode(counter_v));
      counter_v += STEP_V;
    }
    last_time = millis();
  }
}


//
// Handle Button
//
void handleButtons() {
  if (btns[BTN_ON_VAH].state && state_h == BridgeState::BR_OFF) {
    counter_v = 0;
    state_h = BridgeState::BR_FORWARD;
    setBridge(state_h);
    openFileMicroSd();
  }

  if (!btns[BTN_ON_VAH].state && state_h != BridgeState::BR_OFF) {
    counter_v = 0;
    dacWrite(DAC_OFF);
    waitOutputOff(WAIT_DISHARGE);
    state_h = BridgeState::BR_OFF;
    setBridge(state_h);
    closeFileMicroSd();
  }

  if (btns[BTN_LCD].state != backlightOn) {
    backlightOn = btns[BTN_LCD].state;

    if (backlightOn)
      lcd.backlight();
    else
      lcd.noBacklight();
  }
}


//
// SETUP
//
void setup() {
  // I2C Init
  Wire.setSDA(PB7);
  Wire.setSCL(PB6);
  Wire.begin();

  // H - bridge
  digitalWrite(K_TL, HIGH); digitalWrite(K_BR, HIGH);
  digitalWrite(K_TR, HIGH); digitalWrite(K_BL, HIGH);
  pinMode(K_TL, OUTPUT); pinMode(K_BR, OUTPUT);
  pinMode(K_TR, OUTPUT); pinMode(K_BL, OUTPUT);

  // LCD Init
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("VACH init");
  lcd.setCursor(0, 1);
  lcd.print("Voltage Programm");

  delay(3000);
  lcd.clear();

  // INA226 Init: вихідний обов'язковий, вхідний — якщо є
  if (!inaOut.begin()) {
    lcd.setCursor(0, 0);
    lcd.print("INA OUT missing");
    while (1);
  }
  inaOut.setMaxCurrentShunt(I_MAX, 0.010);
  inaOut.setAverage(INA226_16_SAMPLES);

  inaInOk = inaIn.begin();
  if (inaInOk) {
    inaIn.setMaxCurrentShunt(I_MAX, 0.010);
    inaIn.setAverage(INA226_16_SAMPLES);
  }
  lcd.clear();

  // DAC -> Voltage Programm
  pinMode(DAC_CS, OUTPUT);
  digitalWrite(DAC_CS, HIGH);
  SPI.begin();
  dacWrite(DAC_OFF);

  if (!waitOutputOff(WAIT_DISHARGE)) {
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("DISHARGE ERROR");
  }

  // Buttons PinMode -> INPUT PULLUP
  for (uint8_t i = 0; i < n_btn; i++) {
    pinMode(btns[i].pin, INPUT_PULLUP);
  }

  // MicroSd Init
  sd_flag = sd.begin(SdSpiConfig(SD_CS, DEDICATED_SPI, SD_SCK_MHZ(4), &SPI_2));
  lcd.clear();
  lcd.setCursor(0, 0);

  if (sd_flag)
    lcd.print("SD OK");
  else
    lcd.print("SD ERROR");

  lcd.setCursor(0, 1);
  lcd.print(inaInOk ? "INA IN OK" : "INA IN missing");
  delay(1500);
  lcd.clear();
}


//
// LOOP
//
void loop() {
  updateButtons();
  handleButtons();

  values[0] = inaInOk ? inaIn.getBusVoltage() : 0.0f;
  values[1] = inaOut.getBusVoltage();
  values[2] = inaInOk ? inaIn.getCurrent_mA() : 0.0f;
  values[3] = inaOut.getCurrent_mA();

  writeDataVah();
  updateLCD();
}