import tkinter as tk
from tkinter import messagebox
from gui.interface import SignLanguageApp


def main():
    root = tk.Tk()
    try:
        SignLanguageApp(root)
        root.mainloop()
    except FileNotFoundError as exc:
        messagebox.showerror("Missing Model", str(exc))
        root.destroy()


if __name__ == "__main__":
    main()
