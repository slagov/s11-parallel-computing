import random
import time
from typing import Optional, Tuple
from multiprocessing import Process, Queue, Manager, Value
from dataclasses import dataclass
import ctypes


@dataclass
class EllipticCurve:
    """Параметры эллиптической кривой: y^2 = x^3 + a·x + b mod p"""
    a: int
    b: int
    p: int


@dataclass
class Point:
    """Точка на эллиптической кривой или бесконечно удаленная точка (O)"""
    x: Optional[int]
    y: Optional[int]
    curve: EllipticCurve

    def is_infinity(self) -> bool:
        return self.x is None and self.y is None

    def __eq__(self, other) -> bool:
        if self.is_infinity() and other.is_infinity():
            return True
        if self.is_infinity() or other.is_infinity():
            return False
        return self.x == other.x and self.y == other.y

    def __hash__(self) -> int:
        return hash((self.x, self.y)) if not self.is_infinity() else 0

    def __str__(self) -> str:
        return "O" if self.is_infinity() else f"({self.x}, {self.y})"


# БАЗОВЫЕ ОПЕРАЦИИ

def mod_inverse(a: int, p: int) -> int:
    """Модулярная инверсия через pow"""
    return pow(a, -1, p)


def point_addition(P: Point, Q: Point) -> Point:
    """Сложение двух точек на эллиптической кривой"""
    curve = P.curve
    
    if P.is_infinity():
        return Q
    if Q.is_infinity():
        return P
    
    # P = -Q (сумма равна бесконечности)
    if P.x == Q.x and (P.y + Q.y) % curve.p == 0:
        return Point(None, None, curve)
    
    # Удвоение точки или сложение разных точек
    if P == Q:
        if P.y == 0:  # Касательная вертикальна
            return Point(None, None, curve)
        s = (3 * P.x * P.x + curve.a) * mod_inverse(2 * P.y, curve.p) % curve.p
    else:
        dx = (Q.x - P.x) % curve.p
        dy = (Q.y - P.y) % curve.p
        s = dy * mod_inverse(dx, curve.p) % curve.p
    
    # Вычисление результирующей точки
    x_r = (s * s - P.x - Q.x) % curve.p
    y_r = (s * (P.x - x_r) - P.y) % curve.p
    
    return Point(x_r, y_r, curve)


def scalar_multiply(k: int, P: Point) -> Point:
    """Умножение точки на скаляр (двоичный метод)"""
    if k == 0 or P.is_infinity():
        return Point(None, None, P.curve)
    
    result = Point(None, None, P.curve)
    addend = P
    
    while k:
        if k & 1:
            result = point_addition(result, addend)
        addend = point_addition(addend, addend)
        k >>= 1
    
    return result


def is_distinguished(point: Point, bits: int = 8) -> bool:
    """
    Проверка, является ли точка различимой.
    Точка считается различимой, если младшие bits битов её x-координаты равны 0.
    Согласно статье: точка различима, если (x & ((1 << bits) - 1)) == 0
    """
    if point.is_infinity():
        return False
    
    # Маска для проверки младших bits битов
    mask = (1 << bits) - 1
    
    # Точка различима, если младшие bits битов x равны 0
    return (point.x & mask) == 0


def next_step(R: Point, a: int, b: int, P: Point, Q: Point, N: int) -> Tuple[Point, int, int]:
    """
    Одна итерация ро-метода Полларда.
    Разбиение на три множества в зависимости от x координаты.
    """
    if R.is_infinity():
        return point_addition(R, P), (a + 1) % N, b
    
    # Разбиение на 3 множества по x mod 3
    partition = R.x % 3
    
    if partition == 0:
        return point_addition(R, P), (a + 1) % N, b
    elif partition == 1:
        return point_addition(R, Q), a, (b + 1) % N
    else:  # partition == 2
        return point_addition(R, R), (2 * a) % N, (2 * b) % N


# ОДНОПОТОЧНЫЙ АЛГОРИТМ

def pollard_rho_sequential(curve: EllipticCurve, P: Point, Q: Point, 
                          N: int, max_iter: int = 10**6, bits: int = 8) -> Tuple[Optional[int], int, str]:
    """
    Однопоточная реализация ро-метода Полларда.
    Возвращает: (результат, итерации, информация о коллизии)
    """
    
    theta = 1 << bits
    max_steps = 20 * theta  # Максимальные шаги между различимыми точками
    distinguished_points = {}
    total_iterations = 0
    
    start_time = time.time()
    
    while total_iterations < max_iter:
        # Случайное начальное приближение
        a_start = random.randint(0, N-1)
        b_start = random.randint(0, N-1)
        R = point_addition(scalar_multiply(a_start, P), scalar_multiply(b_start, Q))
        a, b = a_start, b_start
        
        # Итерации до нахождения различимой точки или превышения max_steps
        for _ in range(max_steps):
            if total_iterations >= max_iter:
                break
                
            R, a, b = next_step(R, a, b, P, Q, N)
            total_iterations += 1
            
            if is_distinguished(R, bits):
                point_key = str(R)
                
                # Проверка на коллизию
                if point_key in distinguished_points:
                    old_a, old_b = distinguished_points[point_key]
                    
                    # Решение линейного сравнения: da = a - old_a, db = old_b - b
                    db = (old_b - b) % N
                    da = (a - old_a) % N
                    
                    if db != 0:
                        try:
                            inv_db = mod_inverse(db, N)
                            k = (da * inv_db) % N
                            
                            # Проверка корректности: k*P == Q?
                            if scalar_multiply(k, P) == Q:
                                elapsed = time.time() - start_time
                                collision_info = f"Коллизия в точке {R}: (a={old_a}, b={old_b}) и (a={a}, b={b})"
                                return k, total_iterations, collision_info
                        except ValueError:
                            pass
                
                # Сохраняем различимую точку
                distinguished_points[point_key] = (a, b)
                break
    
    elapsed = time.time() - start_time
    return None, total_iterations, f"Не найдено за {elapsed:.2f} сек"


# ПАРАЛЛЕЛЬНЫЙ АЛГОРИТМ

def slave_process(worker_id: int, 
                  task_queue: Queue, 
                  result_queue: Queue,
                  stop_flag,
                  P: Point,
                  Q: Point,
                  N: int,
                  bits: int = 8):
    """
    Процесс-исполнитель. Выполняет итерации ро-метода для заданных начальных точек.
    Отправляет различимые точки в result_queue.
    """
    max_steps = 20 * (1 << bits)  # Максимальные шаги без нахождения различимой точки
    
    while not stop_flag.value:
        try:
            # Получение задачи: (начальное a, начальное b, максимальные итерации)
            a_start, b_start, max_iter = task_queue.get(timeout=0.5)
            if a_start is None:  # Сигнал завершения
                break
            
            # Инициализация
            a, b = a_start, b_start
            R = point_addition(scalar_multiply(a, P), scalar_multiply(b, Q))
            steps = 0
            
            # Выполнение итераций
            for _ in range(max_iter):
                if stop_flag.value:
                    break
                
                R, a, b = next_step(R, a, b, P, Q, N)
                steps += 1
                
                if is_distinguished(R, bits):
                    # Отправка различимой точки
                    result_queue.put({
                        'worker_id': worker_id,
                        'point': str(R),
                        'x': R.x,
                        'y': R.y,
                        'a': a,
                        'b': b,
                        'steps': steps
                    })
                    break
                
                if steps >= max_steps:
                    break
            
            # Отправка результата (даже если не нашли различимую точку)
            if not stop_flag.value:
                result_queue.put({
                    'worker_id': worker_id,
                    'point': None,
                    'steps': steps
                })
                
        except:
            break


def parallel_pollard_rho(curve: EllipticCurve, 
                         P: Point, 
                         Q: Point, 
                         N: int,
                         num_processes: int = 4,
                         bits: int = 8,
                         max_total_iter: int = 5*10**6) -> Tuple[Optional[int], int, str]:
    """
    Параллельная реализация ро-метода Полларда.
    Master-slave архитектура с общей очередью задач и результатов
    """
    # Инициализация процессов
    num_workers = max(1, num_processes - 1)
    manager = Manager()
    task_queue = manager.Queue()
    result_queue = manager.Queue()
    stop_flag = Value(ctypes.c_bool, False)
    
    # Словарь для хранения различимых точек: ключ -> (a, b, worker_id)
    distinguished_points = {}
    
    # Запуск воркеров
    workers = []
    for i in range(num_workers):
        worker = Process(target=slave_process, 
                        args=(i, task_queue, result_queue, stop_flag, P, Q, N, bits))
        workers.append(worker)
        worker.start()
    
    # Начальные задачи для воркеров
    for _ in range(num_workers * 2):
        task_queue.put((random.randint(0, N-1), random.randint(0, N-1), 50000))
    
    # Обработка результатов мастер-процессом
    total_iterations = 0
    
    try:
        while total_iterations < max_total_iter and not stop_flag.value:
            try:
                result = result_queue.get(timeout=0.1)
                total_iterations += result['steps']
                
                # Если нашли различимую точку
                if result['point'] is not None:
                    point_key = result['point']
                    
                    if point_key in distinguished_points:
                        # Найдена коллизия
                        old_a, old_b, old_worker = distinguished_points[point_key]
                        current_a, current_b = result['a'], result['b']
                        
                        # Решение линейного сравнения: da = current_a - old_a, db = old_b - current_b
                        db = (old_b - current_b) % N
                        da = (current_a - old_a) % N
                        
                        if db != 0:
                            try:
                                inv_db = mod_inverse(db, N)
                                k = (da * inv_db) % N
                                
                                # Проверка корректности: k*P == Q?
                                if scalar_multiply(k, P) == Q:
                                    stop_flag.value = True
                                    collision_info = (
                                        f"Коллизия в точке {result['point']}: "
                                        f"процесс {old_worker} (a={old_a}, b={old_b}) и "
                                        f"процесс {result['worker_id']} (a={current_a}, b={current_b})"
                                    )
                                    
                                    # Останавливаем все процессы
                                    for _ in range(num_workers):
                                        task_queue.put((None, None, None))
                                    
                                    return k, total_iterations, collision_info
                            except ValueError:
                                pass
                    
                    # Сохраняем новую различимую точку
                    distinguished_points[point_key] = (result['a'], result['b'], result['worker_id'])
                
                # Добавляем новую задачу в очередь
                if not stop_flag.value:
                    task_queue.put((random.randint(0, N-1), random.randint(0, N-1), 50000))
                    
            except:
                continue
                
    except KeyboardInterrupt:
        stop_flag.value = True
    
    finally:
        # Корректное завершение всех процессов
        stop_flag.value = True
        for _ in range(num_workers):
            task_queue.put((None, None, None))
        
        for worker in workers:
            worker.join(timeout=1.0)
            if worker.is_alive():
                worker.terminate()
    
    return None, total_iterations, f"Не найдено за {total_iterations:,} итераций"


# ТЕСТИРОВАНИЕ И СРАВНЕНИЕ

def verify_point_on_curve(point: Point, curve: EllipticCurve) -> bool:
    """Проверяет, лежит ли точка на заданной эллиптической кривой"""
    if point.is_infinity():
        return True
    
    left = (point.y * point.y) % curve.p
    right = (point.x**3 + curve.a * point.x + curve.b) % curve.p
    return left == right


def run_comparison(curve: EllipticCurve, P: Point, Q: Point, max_iter: int = 10**7, bits: int = 8):
    """
    Сравнение производительности однопоточного и параллельного алгоритмов
    """
    print(f"\n{'='*70}")
    print("СРАВНЕНИЕ АЛГОРИТМОВ РО-МЕТОДА ПОЛЛАРДА")
    print(f"{'='*70}")
    print(f"Кривая: y² = x³ + {curve.a}·x + {curve.b} mod {curve.p}")
    print(f"Базовая точка P = {P}")
    print(f"Целевая точка Q = {Q}")
    print(f"Порядок N = {curve.p}")
    
    # Проверка корректности точек
    print("\n✓ Проверка точек на кривой:")
    for point, name in [(P, "P"), (Q, "Q")]:
        if verify_point_on_curve(point, curve):
            print(f"  {name}: корректна")
        else:
            print(f"  {name}: НЕ корректна! Точка не лежит на кривой")
            return
    
    test_configs = [
        (1, "1-поточный"),
        (2, "2-поточный"),
        (3, "3-поточный"),
        (4, "4-поточный"),
        (5, "5-поточный"),
        (6, "6-поточный"),
        (7, "7-поточный"),
        (8, "8-поточный"),
        (9, "9-поточный"),
        (10, "10-поточный"),
        (11, "11-поточный"),
        (12, "12-поточный"),
    ]
    
    results = []
    
    for num_proc, description in test_configs:
        print(f"\n{'─'*50}")
        print(f"{description}...")
        
        start_time = time.time()
        
        if num_proc == 1:
            result, iterations, info = pollard_rho_sequential(
                curve, P, Q, curve.p, max_iter=max_iter, bits=bits
            )
        else:
            result, iterations, info = parallel_pollard_rho(
                curve, P, Q, curve.p, 
                num_processes=num_proc,
                bits=bits,
                max_total_iter=max_iter
            )
        
        elapsed = time.time() - start_time
        
        # Проверка результата
        if result is not None:
            check = scalar_multiply(result, P)
            verified = check == Q
            result_str = f"k = {result} {'✓' if verified else '✗'}"
        else:
            result_str = "Не найдено"
            verified = False
        
        results.append({
            'processors': num_proc,
            'description': description,
            'time': elapsed,
            'iterations': iterations,
            'result': result_str,
            'info': info,
            'verified': verified
        })
        if result is not None:
            print(f"  Информация: {info}")
    
    # Вывод сводной таблицы результатов
    print(f"\n{'='*100}")
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print(f"{'='*100}")
    print(f"{'Метод':<15} {'Время (с)':<12} {'Итераций':<15} {'Результат':<20} {'Информация':<40}")
    print(f"{'-'*100}")
    
    for r in results:
        info_short = r['info']
        if len(info_short) > 37:
            info_short = info_short[:34] + "..."
        print(f"{r['description']:<15} {r['time']:<12.2f} {r['iterations']:<15,} {r['result']:<20} {info_short:<40}")

if __name__ == "__main__":
    # пример 1
    # curve = EllipticCurve(a=344, b=212, p=9781)
    # P = Point(x=137, y=324, curve=curve)
    # Q = Point(x=5151, y=8026, curve=curve)
    # k = 100
    
    # пример 2
    curve = EllipticCurve(a=5, b=7, p=999_999_937)
    P = Point(x=2, y=5, curve=curve)
    Q = Point(x=83089165, y=246056076, curve=curve)
    
    print("ДЕМОНСТРАЦИЯ РО-МЕТОДА ПОЛЛАРДА ДЛЯ ЭЛЛИПТИЧЕСКИХ КРИВЫХ")
    
    run_comparison(curve, P, Q, max_iter=10**10)
