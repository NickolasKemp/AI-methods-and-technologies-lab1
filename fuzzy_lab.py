#!/usr/bin/env python3
"""
Лабораторна робота 1: Нечіткі множини та функції приналежності
Програма для демонстрації різних типів функцій приналежності та логічних операцій
"""

import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import sys
from typing import Tuple, List


class FuzzyLab:
    """Клас для виконання лабораторної роботи з нечіткими множинами"""
    
    def __init__(self):
        """Ініціалізація базової універсальної множини"""
        self.x = np.linspace(0, 10, 1000)
        self.fig_count = 1
    
    def show_plot(self, title: str, save: bool = False) -> None:
        """Відображення поточного графіка"""
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlabel('x')
        plt.ylabel('μ(x)')
        
        if save:
            filename = f"task_{self.fig_count}_{title.replace(' ', '_').replace(':', '').replace(',', '')}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Графік збережено як: {filename}")
        
        plt.show()
        self.fig_count += 1
    
    def task_1_triangular_trapezoidal(self) -> None:
        """Завдання 1: Трикутна і трапецієподібна функції приналежності"""
        print("\n=== ЗАВДАННЯ 1: Трикутна і трапецієподібна функції ===")
        
        # Параметри (довільні значення)
        a, b, c = 2, 5, 8  # для трикутної
        a_trap, b_trap, c_trap, d_trap = 2, 4, 6, 8  # для трапецієподібної
        
        triangular = fuzz.trimf(self.x, [a, b, c])
        trapezoidal = fuzz.trapmf(self.x, [a_trap, b_trap, c_trap, d_trap])
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.x, triangular, 'b-', linewidth=2, label=f"Трикутна (a={a}, b={b}, c={c})")
        plt.plot(self.x, trapezoidal, 'r--', linewidth=2, label=f"Трапецієподібна (a={a_trap}, b={b_trap}, c={c_trap}, d={d_trap})")
        
        self.show_plot("Функції приналежності: трикутна і трапецієподібна")
    
    def task_2_gaussian_functions(self) -> None:
        """Завдання 2: Проста і двостороння функції приналежності Гаусса"""
        print("\n=== ЗАВДАННЯ 2: Гаусові функції ===")
        
        # Параметри (довільні значення)
        center1, sigma1 = 5, 1.5  # проста гаусова
        center2_left, sigma2_left = 3, 1  # ліва частина двосторонньої
        center2_right, sigma2_right = 7, 1  # права частина двосторонньої
        
        gauss_simple = fuzz.gaussmf(self.x, center1, sigma1)
        gauss_double = fuzz.gauss2mf(self.x, center2_left, sigma2_left, center2_right, sigma2_right)
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.x, gauss_simple, 'b-', linewidth=2, label=f"Проста гаусова (центр={center1}, σ={sigma1})")
        plt.plot(self.x, gauss_double, 'r--', linewidth=2, label=f"Двостороння гаусова (ліва: {center2_left}, {sigma2_left}; права: {center2_right}, {sigma2_right})")
        
        self.show_plot("Гаусові функції приналежності")
    
    def task_3_generalized_bell(self) -> None:
        """Завдання 3: Функція приналежності 'узагальнений дзвін'"""
        print("\n=== ЗАВДАННЯ 3: Узагальнений дзвін ===")
        
        # Параметри (довільні значення)
        a, b, c = 2, 3, 5
        
        bell = fuzz.gbellmf(self.x, a, b, c)
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.x, bell, 'g-', linewidth=2, label=f"Узагальнений дзвін (a={a}, b={b}, c={c})")
        
        self.show_plot("Функція приналежності 'узагальнений дзвін'")
    
    def task_4_sigmoid_functions(self) -> None:
        """Завдання 4: Набір сігмоїдних функцій"""
        print("\n=== ЗАВДАННЯ 4: Сігмоїдні функції ===")
        
        # Параметри (довільні значення)
        sig_center, sig_slope = 5, 1  # основна одностороння
        dsig_left_center, dsig_left_slope = 2, 3  # ліва частина двосторонньої
        dsig_right_center, dsig_right_slope = 7, 2  # права частина двосторонньої
        psig_left_center, psig_left_slope = 2, 3  # ліва частина несиметричної
        psig_right_center, psig_right_slope = 7, 2  # права частина несиметричної
        
        sig = fuzz.sigmf(self.x, sig_center, sig_slope)
        dsig = fuzz.dsigmf(self.x, dsig_left_center, dsig_left_slope, dsig_right_center, dsig_right_slope)
        psig = fuzz.psigmf(self.x, psig_left_center, psig_left_slope, psig_right_center, psig_right_slope)
        
        plt.figure(figsize=(12, 8))
        plt.plot(self.x, sig, 'b-', linewidth=2, label=f"Основна одностороння (центр={sig_center}, нахил={sig_slope})")
        plt.plot(self.x, dsig, 'r--', linewidth=2, label=f"Двостороння (різниця сигмоїд)")
        plt.plot(self.x, psig, 'g:', linewidth=2, label=f"Несиметрична (добуток сигмоїд)")
        
        self.show_plot("Сігмоїдні функції приналежності")
    
    def task_5_polynomial_functions(self) -> None:
        """Завдання 5: Поліноміальні функції (Z-, PI-, S-функції)"""
        print("\n=== ЗАВДАННЯ 5: Поліноміальні функції ===")
        
        # Параметри (довільні значення)
        z_a, z_b = 2, 6  # Z-функція
        pi_a, pi_b, pi_c, pi_d = 2, 4, 6, 8  # PI-функція
        s_a, s_b = 4, 8  # S-функція
        
        z_func = fuzz.zmf(self.x, z_a, z_b)
        pi_func = fuzz.pimf(self.x, pi_a, pi_b, pi_c, pi_d)
        s_func = fuzz.smf(self.x, s_a, s_b)
        
        plt.figure(figsize=(12, 8))
        plt.plot(self.x, z_func, 'b-', linewidth=2, label=f"Z-функція (a={z_a}, b={z_b})")
        plt.plot(self.x, pi_func, 'r--', linewidth=2, label=f"PI-функція (a={pi_a}, b={pi_b}, c={pi_c}, d={pi_d})")
        plt.plot(self.x, s_func, 'g:', linewidth=2, label=f"S-функція (a={s_a}, b={s_b})")
        
        self.show_plot("Поліноміальні функції приналежності")
    
    def task_6_minmax_interpretation(self) -> None:
        """Завдання 6: Мінімаксна інтерпретація логічних операторів"""
        print("\n=== ЗАВДАННЯ 6: Мінімаксна інтерпретація ===")
        
        # Створюємо дві нечіткі множини
        f1 = fuzz.gaussmf(self.x, 3, 1)
        f2 = fuzz.gaussmf(self.x, 7, 1)
        
        # Мінімаксні операції
        and_min = np.fmin(f1, f2)  # кон'юнкція (мінімум)
        or_max = np.fmax(f1, f2)   # диз'юнкція (максимум)
        
        plt.figure(figsize=(12, 8))
        plt.plot(self.x, f1, 'b--', linewidth=2, label="F1 (центр=3, σ=1)")
        plt.plot(self.x, f2, 'g--', linewidth=2, label="F2 (центр=7, σ=1)")
        plt.plot(self.x, and_min, 'r-', linewidth=2, label="AND (мінімум)")
        plt.plot(self.x, or_max, 'm-', linewidth=2, label="OR (максимум)")
        
        self.show_plot("Мінімаксна інтерпретація логічних операторів")
    
    def task_7_probabilistic_interpretation(self) -> None:
        """Завдання 7: Імовірнісна інтерпретація кон'юнктивних і диз'юнктивних операторів"""
        print("\n=== ЗАВДАННЯ 7: Імовірнісна інтерпретація ===")
        
        # Використовуємо ті ж множини, що й у завданні 6
        f1 = fuzz.gaussmf(self.x, 3, 1)
        f2 = fuzz.gaussmf(self.x, 7, 1)
        
        # Імовірнісні операції
        and_prob = f1 * f2  # кон'юнкція (добуток)
        or_prob = f1 + f2 - f1 * f2  # диз'юнкція (алгебраїчна сума)
        
        plt.figure(figsize=(12, 8))
        plt.plot(self.x, f1, 'b--', linewidth=2, label="F1 (центр=3, σ=1)")
        plt.plot(self.x, f2, 'g--', linewidth=2, label="F2 (центр=7, σ=1)")
        plt.plot(self.x, and_prob, 'r-', linewidth=2, label="AND (добуток)")
        plt.plot(self.x, or_prob, 'm-', linewidth=2, label="OR (алгебраїчна сума)")
        
        self.show_plot("Імовірнісна інтерпретація логічних операторів")
    
    def task_8_fuzzy_complement(self) -> None:
        """Завдання 8: Доповнення нечіткої множини"""
        print("\n=== ЗАВДАННЯ 8: Доповнення нечіткої множини ===")
        
        # Створюємо нечітку множину
        f1 = fuzz.gaussmf(self.x, 5, 1.5)
        
        # Доповнення (NOT)
        complement = 1 - f1
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.x, f1, 'b--', linewidth=2, label="F1 (оригінальна множина)")
        plt.plot(self.x, complement, 'r-', linewidth=2, label="NOT F1 (доповнення)")
        
        self.show_plot("Доповнення нечіткої множини")
    
    def run_all_tasks(self) -> None:
        """Запуск всіх завдань послідовно"""
        print("🚀 Запуск всіх завдань лабораторної роботи...")
        
        tasks = [
            self.task_1_triangular_trapezoidal,
            self.task_2_gaussian_functions,
            self.task_3_generalized_bell,
            self.task_4_sigmoid_functions,
            self.task_5_polynomial_functions,
            self.task_6_minmax_interpretation,
            self.task_7_probabilistic_interpretation,
            self.task_8_fuzzy_complement
        ]
        
        for i, task in enumerate(tasks, 1):
            try:
                task()
                print(f"✅ Завдання {i} виконано успішно")
            except Exception as e:
                print(f"❌ Помилка у завданні {i}: {e}")
        
        print("\n🎉 Всі завдання виконано!")
    
    def show_menu(self) -> None:
        """Відображення головного меню"""
        print("\n" + "="*60)
        print("🧠 ЛАБОРАТОРНА РОБОТА 1: НЕЧІТКІ МНОЖИНИ")
        print("="*60)
        print("1.  Трикутна і трапецієподібна функції приналежності")
        print("2.  Проста і двостороння функції приналежності Гаусса")
        print("3.  Функція приналежності 'узагальнений дзвін'")
        print("4.  Набір сігмоїдних функцій")
        print("5.  Поліноміальні функції (Z-, PI-, S-функції)")
        print("6.  Мінімаксна інтерпретація логічних операторів")
        print("7.  Імовірнісна інтерпретація операторів")
        print("8.  Доповнення нечіткої множини")
        print("9.  Запустити всі завдання")
        print("0.  Вихід")
        print("="*60)
    
    def run(self) -> None:
        """Головний цикл програми"""
        while True:
            self.show_menu()
            
            try:
                choice = input("\nВиберіть завдання (0-9): ").strip()
                
                if choice == '0':
                    print("👋 До побачення!")
                    break
                elif choice == '1':
                    self.task_1_triangular_trapezoidal()
                elif choice == '2':
                    self.task_2_gaussian_functions()
                elif choice == '3':
                    self.task_3_generalized_bell()
                elif choice == '4':
                    self.task_4_sigmoid_functions()
                elif choice == '5':
                    self.task_5_polynomial_functions()
                elif choice == '6':
                    self.task_6_minmax_interpretation()
                elif choice == '7':
                    self.task_7_probabilistic_interpretation()
                elif choice == '8':
                    self.task_8_fuzzy_complement()
                elif choice == '9':
                    self.run_all_tasks()
                else:
                    print("❌ Невірний вибір! Спробуйте ще раз.")
                
                if choice in ['1', '2', '3', '4', '5', '6', '7', '8']:
                    input("\nНатисніть Enter для повернення до меню...")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Програма завершена користувачем")
                break
            except Exception as e:
                print(f"❌ Помилка: {e}")
                input("Натисніть Enter для продовження...")


def main():
    """Точка входу в програму"""
    try:
        lab = FuzzyLab()
        lab.run()
    except ImportError as e:
        print(f"❌ Помилка імпорту: {e}")
        print("💡 Переконайтеся, що встановлені всі необхідні пакети:")
        print("   pip3 install -r requirements.txt")
    except Exception as e:
        print(f"❌ Неочікувана помилка: {e}")


if __name__ == "__main__":
    main()
