import os
import sys

def print_menu():
    print("=" * 60)
    print("      DRIVER DROWSINESS DETECTION SYSTEM - MAIN MENU      ")
    print("=" * 60)
    print(" Please select an action to execute:")
    print(" [1] Generate Alarm WAV Sound (generate_alarm.py)")
    print(" [2] Generate Synthetic Eye Dataset (generate_dataset.py)")
    print(" [3] Train CNN Classifier Model (train.py)")
    print(" [4] Run Real-Time Webcam Drowsiness Detection (detect_drowsiness.py)")
    print(" [5] Run Complete Setup (Steps 1, 2, 3 in sequence)")
    print(" [6] Exit")
    print("=" * 60)

def main():
    while True:
        print_menu()
        choice = input("Enter choice (1-6): ").strip()
        
        if choice == '1':
            print("\n>>> Launching Alarm Audio Generator...")
            try:
                import generate_alarm
                generate_alarm.generate_beep()
            except Exception as e:
                print(f"Error during audio generation: {e}")
            print("\n")
            
        elif choice == '2':
            print("\n>>> Launching Dataset Generator...")
            try:
                import generate_dataset
                generate_dataset.build_dataset()
            except Exception as e:
                print(f"Error during dataset generation: {e}")
            print("\n")
            
        elif choice == '3':
            print("\n>>> Launching Model Training Script...")
            try:
                import train
                train.train_model()
            except Exception as e:
                print(f"Error during model training: {e}")
            print("\n")
            
        elif choice == '4':
            print("\n>>> Launching Real-Time Detection...")
            try:
                import detect_drowsiness
                detect_drowsiness.start_detection()
            except Exception as e:
                print(f"Error starting real-time detection: {e}")
            print("\n")
            
        elif choice == '5':
            print("\n>>> Running Full System Setup (Alarm -> Dataset -> Model Training)...")
            try:
                import generate_alarm
                generate_alarm.generate_beep()
                
                import generate_dataset
                generate_dataset.build_dataset()
                
                import train
                train.train_model()
                print("\n>>> FULL SYSTEM SETUP COMPLETED SUCCESSFULLY! <<<")
            except Exception as e:
                print(f"Error during full setup execution: {e}")
            print("\n")
            
        elif choice == '6':
            print("\nThank you for using the Driver Drowsiness Detection System. Goodbye!")
            sys.exit(0)
            
        else:
            print("\nInvalid choice! Please enter a number from 1 to 6.\n")

if __name__ == "__main__":
    main()
