import tkinter as tk

from gui import ButterworthApp


def main():

    root = tk.Tk()

    app = ButterworthApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()
