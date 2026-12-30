import speech_recognition as sr


def transcribe_wavefile(filename, language):
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio, language=language)
