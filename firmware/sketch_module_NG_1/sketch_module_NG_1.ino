#include <Wire.h>
#include <SoftwareSerial.h>
#include <Adafruit_ADS1X15.h>

//
// MODULE NUMBER GENERATION # 2
//

// ADS
Adafruit_ADS1115 ads1;
Adafruit_ADS1115 ads2;

const int pinTran = 2;
const int pinLedGreen = 4;
const int pinLedYellow = 3;

const int pinRxUnused = 6;
const int pinCentralSerial = 5;
SoftwareSerial centralSerial(pinRxUnused, pinCentralSerial);

const unsigned long TIME_ON = 5000;
const unsigned long TIME_OFF = 50000;
const unsigned long LED_FLASH_MS = 50;

bool state_voltmater = true;
unsigned long past_millis = 0;
unsigned long ledGreenOnTime = 0;

int bit_count = 0;
int last_bit = -1;
byte random_byte = 0;

void setup() {
  Serial.begin(115200);
  centralSerial.begin(19200);

  delay(500); // Даємо час для ініціалізації порту замість while(!Serial)
  
  pinMode(pinTran, OUTPUT);
  pinMode(pinLedGreen, OUTPUT);
  pinMode(pinLedYellow, OUTPUT);   
  digitalWrite(pinTran, HIGH);
  digitalWrite(pinLedGreen, LOW);
  digitalWrite(pinLedYellow, HIGH);

  Wire.begin();

  Serial.println("Initializing ADS1115 #1...");
  if (!ads1.begin(0x48)) {
    Serial.println("ERROR: ADS1115_1 (0x48) not responding!");
    while (1);
  }

  Serial.println("Initializing ADS1115 #2...");
  if (!ads2.begin(0x49)) {
    Serial.println("ERROR: ADS1115_2 (0x49) not responding!");
    while (1);
  }

  ads1.setGain(GAIN_ONE);
  ads2.setGain(GAIN_ONE);
  ads1.setDataRate(RATE_ADS1115_860SPS);
  ads2.setDataRate(RATE_ADS1115_860SPS);
  
  Serial.println("System Ready!");
}

//
//
//
//
void voltmeter_control() {
  unsigned long current_millis = millis();

  if (state_voltmater)
  {
    if (current_millis - past_millis >= TIME_ON)
    {
      state_voltmater = false;
      digitalWrite(pinTran, LOW);
      past_millis = current_millis;
    }
  }
  else
  {
    if (current_millis - past_millis >= TIME_OFF)
    {
      state_voltmater = true;
      digitalWrite(pinTran, HIGH);
      past_millis = current_millis;
    }
  }

  if (state_voltmater) {
    digitalWrite(pinLedYellow, HIGH);
  } else {
    digitalWrite(pinLedYellow, LOW);
  }
}

//
//
//
//
//
void led_green_control()
{
  unsigned long current_millis = millis();

  if (digitalRead(pinLedGreen) == HIGH &&
    current_millis - ledGreenOnTime >= LED_FLASH_MS)
  {
      digitalWrite(pinLedGreen, LOW);
  }
}

// //
// //
// //
// //
// //
// //
void loop() {
  // VOLTMATER CONTROL
  voltmeter_control();

  // LED GREEN CONTROL
  led_green_control();

  // Veriables ADS
  int16_t diff_ch_1, diff_ch_2, diff_ch_3, diff_ch_4; 

  // put your main code here, to run repeatedly:
  diff_ch_1 = ads1.readADC_Differential_0_1();
  diff_ch_2 = ads1.readADC_Differential_2_3();

  diff_ch_3 = ads2.readADC_Differential_0_1();
  diff_ch_4 = ads2.readADC_Differential_2_3();

  int random_value = diff_ch_1 ^ diff_ch_2 ^ diff_ch_3 ^ diff_ch_4;
  int current_bit = random_value & 1;
  
  Serial.print(current_bit);
  Serial.print(",");
  Serial.print(diff_ch_1);
  Serial.print(",");
  Serial.print(diff_ch_2);
  Serial.print(",");
  Serial.print(diff_ch_3);
  Serial.print(",");
  Serial.println(diff_ch_4);
 
  centralSerial.print(current_bit);
  centralSerial.print(",");
  centralSerial.print(diff_ch_1);
  centralSerial.print(",");
  centralSerial.print(diff_ch_2);
  centralSerial.print(",");
  centralSerial.print(diff_ch_3);
  centralSerial.print(",");
  centralSerial.println(diff_ch_4);

  digitalWrite(pinLedGreen, HIGH);
  ledGreenOnTime = millis();
  delay(1);
}