void setup() {
  pinMode(PB6, OUTPUT);
  pinMode(PB7, OUTPUT);
}
void loop() {
  digitalWrite(PB6, HIGH); digitalWrite(PB7, LOW);  delay(2000);
  digitalWrite(PB6, LOW);  digitalWrite(PB7, HIGH); delay(2000);
}