import pandas as pd
from sklearn.model_selection import train_test_split
from functools import reduce

def df_merge_new(users, visits, ads_activity,
                 surf_depth, primary_device, cloud_usage,
                 test_size, random_state):      
    
    # 1. Очистка всех датасетов от дубликатов 
    users = users.drop_duplicates(subset='user_id')
    visits = visits.drop_duplicates(keep = 'first').copy()
    ads_activity = ads_activity.drop_duplicates(subset='user_id')
    surf_depth = surf_depth.drop_duplicates(subset='user_id')
    primary_device = primary_device.drop_duplicates(subset='user_id')
    cloud_usage = cloud_usage.drop_duplicates(subset='user_id')
    
    # 2. Разделение на ID
    train_ids, test_ids = train_test_split(
        users['user_id'], 
        test_size=test_size, 
        stratify=users['age_category'], 
        random_state=random_state
    )

    # Внутренняя функция для генерации признаков из визитов
    def process_visits(v_df):
        v_df = v_df.copy()
        v_df['date'] = pd.to_datetime(v_df['date'])
        
        # Создаем категориальные признаки
        v_df['dow'] = v_df['date'].dt.day_name()
        v_df['is_weekend'] = v_df['date'].dt.dayofweek.map(lambda x: 'weekend' if x >= 5 else 'weekday')
        v_df['daytime_cat'] = v_df['is_weekend'] + '_' + v_df['daytime']
        
        # Разворачиваем в колонки и считаем среднюю активность по пользователю
        cols = ['dow', 'daytime', 'website_category', 'daytime_cat']
        expanded = pd.get_dummies(v_df[cols + ['user_id']], columns=cols)
        user_feats = expanded.groupby('user_id').mean().reset_index()
        
        # Добавляем среднее число сессий в день
        sess = v_df.groupby(['user_id', 'date'])['session_id'].count().groupby('user_id').mean().reset_index()
        sess.columns = ['user_id', 'avg_sessions_per_day']
        
        return pd.merge(user_feats, sess, on='user_id', how='left')

    # 3. Формирование выборок
    final_results = []
    for ids in [train_ids, test_ids]:
        # Фильтруем данные для текущей выборки
        u_sub = users[users['user_id'].isin(ids)]
        v_feats = process_visits(visits[visits['user_id'].isin(ids)])
        
        # Список для последовательного объединения
        to_merge = [u_sub, v_feats, ads_activity, surf_depth, primary_device, cloud_usage]
        
        # Собираем датасет, фильтруя каждую таблицу по нужным ID внутри merge
        df = reduce(lambda left, right: pd.merge(
            left, right[right['user_id'].isin(ids)], on='user_id', how='left'
        ), to_merge)
        
        # Жесткая синхронизация строк по исходным ID
        df = df.set_index('user_id').reindex(ids)
        
        # Разделение на признаки и таргет
        y = df['age_category']
        X = df.drop(columns='age_category')
        final_results.extend([X, y])

    X_train, y_train, X_test, y_test = final_results
    
    # Синхронизация колонок между трейном и тестом (заполнение пропущенных категорий нулями)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
            
    return X_train, X_test, y_train, y_test
