# Test save annotation function directly
def test_save_annotation():
    print("Testing save annotation functionality...")
    
    # Check current state before save
    print(f"Before save - Current index: {session_manager.current_index}")
    print(f"Before save - Annotations count: {len(session_manager.annotations)}")
    
    # Simulate what the interface should do
    try:
        # Test getting current item
        current_item = session_manager.get_current_item()
        if current_item is not None:
            print(f"✅ Current item found: wiki_index {current_item.name}")
            
            # Test adding annotation (simulate what _save_current_annotation does)
            test_annotation = {
                'selected_match': 'test_fcc_id',
                'confidence': 'confident',
                'notes': 'test annotation',
                'reviewer': 'manual_review',
                'candidates_shown': 5
            }
            
            session_manager.add_annotation(test_annotation)
            print("✅ Annotation added successfully")
            
            # Test moving to next item
            can_advance = session_manager.next_item()
            print(f"✅ Can advance to next: {can_advance}")
            
            if can_advance:
                next_item = session_manager.get_current_item()
                print(f"✅ Next item: wiki_index {next_item.name}, brand: {next_item.get('brand_norm')}")
            
            print(f"After save - Current index: {session_manager.current_index}")
            print(f"After save - Annotations count: {len(session_manager.annotations)}")
            
        else:
            print("❌ No current item available")
            
    except Exception as e:
        print(f"❌ Error during save test: {e}")
        import traceback
        traceback.print_exc()

# Run the test
test_save_annotation()