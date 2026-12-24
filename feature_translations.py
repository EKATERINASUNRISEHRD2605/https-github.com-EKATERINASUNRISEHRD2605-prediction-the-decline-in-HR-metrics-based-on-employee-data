"""Русские подписи признаков и категорий в карточке сотрудника."""

FEATURE_TRANSLATIONS = {
    'Salary': 'Текущий оклад',
    'MarketSalary': 'Рыночный оклад по должности',
    'MonthlyBonus': 'Месячная премия',
    'Current Employee Rating': 'Текущая оценка сотрудника',
    'Rec_Years of Experience': 'Опыт работы на момент найма',
    'TrainingCount': 'Количество пройденных обучений',
    'TrainingSuccessRate': 'Доля успешно завершённых обучений',
    'TotalTrainingDays': 'Общее число дней обучения',
    'TotalTrainingCost': 'Общая стоимость обучения',
    'TenureAtSnapshot': 'Стаж в компании на дату среза',
    'SalaryToMarket': 'Оклад относительно рынка',
    'BonusToSalary': 'Размер премии относительно оклада',
    'TotalMonthlyPay': 'Месячная выплата с премией',
    'OvertimeBelowMarket': 'Переработки при окладе ниже рынка',
    'DaysSinceTraining': 'Дней с последнего обучения',
    'HasTraining': 'Наличие обучения',
    'DaysFromApplicationToStart': 'Дней от отклика до начала работы',
    'UniqueTrainingPrograms': 'Количество разных программ обучения',
    'HasInternalTraining': 'Наличие внутреннего обучения',
    'HasExternalTraining': 'Наличие внешнего обучения',
    'PredictedDesiredSalary': 'Прогноз желаемой зарплаты',
    'PredictedSatisfactionScore': 'Прогноз удовлетворённости условиями труда',
    'Title': 'Должность',
    'DepartmentType': 'Подразделение',
    'BusinessUnit': 'Код бизнес-подразделения',
    'EmployeeType': 'Тип занятости',
    'HasOvertime': 'Переработки',
    'Rec_Education Level': 'Уровень образования при найме',
    'Performance Score': 'Оценка результативности',
    'Engagement Score': 'Вовлечённость',
    'Work-Life Balance Score': 'Баланс работы и личной жизни',
}

CATEGORY_TRANSLATIONS = {
    'Title': {
        'Accountant I': 'Бухгалтер I категории',
        'Administrative Assistant': 'Административный ассистент',
        'Area Sales Manager': 'Территориальный менеджер по продажам',
        'BI Developer': 'Разработчик систем бизнес-аналитики',
        'BI Director': 'Директор по бизнес-аналитике',
        'CIO': 'Директор по информационным технологиям',
        'Data Analyst': 'Аналитик данных',
        'Data Architect': 'Архитектор данных',
        'Database Administrator': 'Администратор баз данных',
        'Director of Operations': 'Операционный директор',
        'Director of Sales': 'Директор по продажам',
        'Enterprise Architect': 'Корпоративный архитектор',
        'IT Director': 'Руководитель ИТ-направления',
        'IT Manager - DB': 'Руководитель команды баз данных',
        'IT Manager - Infra': 'Руководитель ИТ-инфраструктуры',
        'IT Manager - Support': 'Руководитель ИТ-поддержки',
        'IT Support': 'Специалист ИТ-поддержки',
        'Network Engineer': 'Сетевой инженер',
        'President & CEO': 'Президент и генеральный директор',
        'Principal Data Architect': 'Главный архитектор данных',
        'Production Manager': 'Руководитель производства',
        'Production Technician I': 'Техник производства I категории',
        'Production Technician II': 'Техник производства II категории',
        'Sales Manager': 'Менеджер по продажам',
        'Senior BI Developer': 'Старший разработчик систем бизнес-аналитики',
        'Shared Services Manager': 'Руководитель общих сервисов',
        'Software Engineer': 'Инженер-программист',
        'Software Engineering Manager': 'Руководитель разработки ПО',
        'Sr. Accountant': 'Старший бухгалтер',
        'Sr. DBA': 'Старший администратор баз данных',
        'Sr. Network Engineer': 'Старший сетевой инженер',
    },
    'DepartmentType': {
        'Admin Offices': 'Административный отдел', 'Executive Office': 'Офис руководства',
        'IT/IS': 'ИТ и информационные системы', 'Production': 'Производство',
        'Sales': 'Продажи', 'Software Engineering': 'Разработка ПО',
    },
    'EmployeeType': {'Contract': 'Контракт', 'Full-Time': 'Полная занятость', 'Part-Time': 'Частичная занятость'},
    'HasOvertime': {'No': 'нет', 'Yes': 'да'},
    'Rec_Education Level': {
        'High School': 'Среднее образование', "Bachelor's Degree": 'Бакалавриат',
        "Master's Degree": 'Магистратура', 'PhD': 'Докторская степень (PhD)',
    },
    'Performance Score': {
        'Exceeds': 'Превышает ожидания', 'Fully Meets': 'Соответствует ожиданиям',
        'Needs Improvement': 'Требуется улучшение', 'PIP': 'План улучшения результативности',
    },
}


def category_translation(feature, value):
    if value == 'Missing':
        return 'Нет данных'
    if feature in ('Engagement Score', 'Work-Life Balance Score') and value in ('1', '2', '3', '4', '5'):
        return f'{value} из 5'
    return CATEGORY_TRANSLATIONS.get(feature, {}).get(value, value)
