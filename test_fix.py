"""Test if the fix works"""
from preprocessing import prepare_data

print("Testing data loading...")
try:
    data = prepare_data('spam.csv', feature_type='tfidf', max_features=100, test_size=0.2)
    print("✅ SUCCESS! Dataset loaded correctly!")
    print(f"Training samples: {data['X_train'].shape[0]}")
    print(f"Test samples: {data['X_test'].shape[0]}")
    print(f"Features: {data['X_train'].shape[1]}")
except Exception as e:
    print(f"❌ ERROR: {e}")
    import traceback
    traceback.print_exc()

