#include <Servo.h>

#define SECOND 1000L
#define MINUTE (60 * SECOND)
#define HOUR (60 * MINUTE)
//#define DAY (24 * HOUR) // Uncomment for actual run
#define DAY (120 * SECOND) // Test setup

const int SERVO_PIN = 9;         // Pin number for the servo motor
const int FILL_DEGREE = 5;       // Starting hole location
const int DISPENSE_DEGREE = 45;  // Dispensing hole location

Servo servo1;

// Setup runs once when the Arduino is turned on
void setup() {
  Serial.begin(9600);
  servo1.attach(SERVO_PIN); // Attach the servo to the specified pin
}

// Loop runs indefinitely after setup completes
void loop() {
  // Move the servo to the fill position
  servo1.write(FILL_DEGREE);
  delay(1500);  // Delay for 1.5 seconds
  
  // Move the servo to the dispense position
  servo1.write(DISPENSE_DEGREE);
  delay(1500);

  // Delay for one day before the next feeding
  delay(DAY);
}